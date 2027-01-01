"""Chartered `RLSpec` ("Path B") voyage runner with step-level preemption-safe checkpoints.

Enables `RunSpec`s with an `rl:` block (`rft`, `grpo`, `simpo`, `rft_then_grpo`) to sail under
`thorp charter sail` with full S1-S5 ledger accounting, step-level preemption checkpoints
(`model.safetensors`, FP32 `optimizer.safetensors`, prompt-buffer cursor, RNG state), and
clean Vast spot preemption auto-rehire recovery.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class RLCheckpointState:
    step: int
    prompt_cursor: int
    policy_version: int
    rl_mode: str
    rng_state: dict[str, Any]
    metrics: dict[str, float]
    tokens_seen: int = 0


def _capture_rng_state() -> dict[str, Any]:
    py_ver, py_inner, py_gauss = random.getstate()
    np_name, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    pt_blob = base64.b64encode(torch.get_rng_state().numpy().tobytes()).decode("ascii")
    return {
        "py": [py_ver, list(py_inner), py_gauss],
        "np": [str(np_name), np_keys.tolist(), int(np_pos), int(np_has_gauss), float(np_cached)],
        "torch_cpu": pt_blob,
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    if not state:
        return
    if "py" in state:
        py_ver, py_inner, py_gauss = state["py"]
        random.setstate((int(py_ver), tuple(int(x) for x in py_inner), py_gauss))
    if "np" in state:
        np_name, np_keys, np_pos, np_has_gauss, np_cached = state["np"]
        np.random.set_state((str(np_name), np.array(np_keys, dtype=np.uint32), int(np_pos), int(np_has_gauss), float(np_cached)))
    if "torch_cpu" in state:
        raw = base64.b64decode(state["torch_cpu"])
        arr = np.frombuffer(raw, dtype=np.uint8).copy()
        torch.set_rng_state(torch.from_numpy(arr))


def _fsync_file(path: Path) -> None:
    with path.open("rb") as fh:
        os.fsync(fh.fileno())


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def save_rl_checkpoint(
    ckpt_dir: Path,
    *,
    step: int,
    prompt_cursor: int,
    policy_version: int,
    rl_mode: str,
    model_weights: dict[str, torch.Tensor],
    optimizer_state: dict[str, torch.Tensor] | None = None,
    metrics: dict[str, float] | None = None,
    tokeniser_id: str = "",
    tokens_seen: int = 0,
) -> Path:
    """Atomically write a preemption-safe RL step checkpoint (`model`, FP32 `optimizer`, `state.json`)."""
    from safetensors.torch import save_file

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = ckpt_dir.with_name(f"{ckpt_dir.name}.tmp.{os.getpid()}")
    backup_dir = ckpt_dir.with_name(f"{ckpt_dir.name}.old.{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        written = ["model.safetensors", "state.json"]
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in model_weights.items()},
            str(tmp_dir / "model.safetensors"),
        )
        if optimizer_state:
            save_file(
                {
                    k: (
                        v.detach().float().cpu().contiguous()
                        if v.dtype == torch.float64
                        else v.detach().cpu().contiguous()
                    )
                    for k, v in optimizer_state.items()
                },
                str(tmp_dir / "optimizer.safetensors"),
            )
            written.append("optimizer.safetensors")
        meta = {
            "step": int(step),
            "prompt_cursor": int(prompt_cursor),
            "policy_version": int(policy_version),
            "rl_mode": str(rl_mode),
            "tokens_seen": int(tokens_seen),
            "rng_state": _capture_rng_state(),
            "metrics": dict(metrics or {}),
            **({"tokeniser_id": tokeniser_id} if tokeniser_id else {}),
        }
        (tmp_dir / "state.json").write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")
        for fn in written:
            _fsync_file(tmp_dir / fn)
        _fsync_dir(tmp_dir)
        if ckpt_dir.exists():
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            os.replace(ckpt_dir, backup_dir)
        try:
            os.replace(tmp_dir, ckpt_dir)
        except Exception:
            if backup_dir.exists() and not ckpt_dir.exists():
                os.replace(backup_dir, ckpt_dir)
            raise
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        _fsync_dir(ckpt_dir.parent)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return ckpt_dir


def load_rl_checkpoint(ckpt_dir: Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], RLCheckpointState]:
    """Load an RL preemption checkpoint and restore exact RNG state + prompt cursor."""
    from safetensors.torch import load_file

    ckpt_dir = Path(ckpt_dir)
    model_w = load_file(str(ckpt_dir / "model.safetensors"))
    opt_path = ckpt_dir / "optimizer.safetensors"
    opt_w = load_file(str(opt_path)) if opt_path.exists() else {}
    raw = json.loads((ckpt_dir / "state.json").read_text(encoding="utf-8"))
    state = RLCheckpointState(
        step=int(raw["step"]),
        prompt_cursor=int(raw.get("prompt_cursor", 0)),
        policy_version=int(raw.get("policy_version", raw["step"])),
        rl_mode=str(raw.get("rl_mode", "grpo")),
        rng_state=dict(raw.get("rng_state") or {}),
        metrics={k: float(v) for k, v in (raw.get("metrics") or {}).items()},
        tokens_seen=int(raw.get("tokens_seen", 0)),
    )
    _restore_rng_state(state.rng_state)
    return model_w, opt_w, state


def latest_rl_checkpoint(run_ckpt_root: Path) -> Path | None:
    """Return the highest `step-*` RL checkpoint directory containing `state.json`, or None."""
    if not run_ckpt_root.exists():
        return None
    best_step = -1
    best_dir: Path | None = None
    for d in run_ckpt_root.iterdir():
        if not d.is_dir() or not d.name.startswith("step-"):
            continue
        if not (d / "state.json").exists() or not (d / "model.safetensors").exists():
            continue
        try:
            s = int(d.name.split("-", 1)[1])
        except ValueError:
            continue
        if s > best_step:
            best_step = s
            best_dir = d
    return best_dir


def is_rl_spec(spec: dict[str, Any]) -> bool:
    """True when a `RunSpec` declares a chartered `rl` block (Path B)."""
    return spec.get("rl") is not None


@dataclass(frozen=True)
class RLProcessGroups:
    """Isolated NCCL process groups for disaggregated RLVR (`Rank 0` sampler, `Ranks 1..W-1` learners).

    Prevents `ZeRO-1`/DDP learner collectives from deadlocking `WORLD` while `Rank 0` is inside
    `batched_generate_torch`, reserving `world_pg` strictly for `sync_weights_every` broadcasts.
    """

    placement: str  # "colocated" | "disaggregated"
    rank: int
    world_size: int
    is_sampler: bool
    is_learner: bool
    learner_ranks: tuple[int, ...]
    learner_pg: Any = None
    world_pg: Any = None


def resolve_rl_placement(spec: dict[str, Any], world_size: int) -> str:
    """Resolve `rl.placement` ('auto' -> 'colocated' for world_size <= 2, 'disaggregated' for >= 4)."""
    rl: Any = spec.get("rl") or {}
    if hasattr(rl, "to_raw_dict"):
        rl = rl.to_raw_dict()
    raw = str(rl.get("placement") or "auto").lower()
    if raw == "disaggregated":
        return "disaggregated" if world_size >= 2 else "colocated"
    if raw == "colocated":
        return "colocated"
    return "disaggregated" if world_size >= 4 else "colocated"


def build_rl_process_groups(
    spec: dict[str, Any],
    *,
    rank: int = 0,
    world_size: int = 1,
    init_nccl_subgroups: bool = False,
) -> RLProcessGroups:
    """Construct isolated sampler/learner topology and optional `torch.distributed` learner sub-group."""
    import torch.distributed as dist

    placement = resolve_rl_placement(spec, world_size)
    if placement == "colocated" or world_size < 2:
        all_ranks = tuple(range(max(1, world_size)))
        w_pg = dist.group.WORLD if (init_nccl_subgroups and dist.is_initialized()) else None
        return RLProcessGroups(
            placement="colocated",
            rank=rank,
            world_size=max(1, world_size),
            is_sampler=True,
            is_learner=True,
            learner_ranks=all_ranks,
            learner_pg=w_pg,
            world_pg=w_pg,
        )

    learner_ranks = tuple(range(1, world_size))
    l_pg = None
    w_pg = None
    if init_nccl_subgroups and dist.is_initialized():
        w_pg = dist.group.WORLD
        # Every rank in WORLD must enter `dist.new_group` in identical order; only ranks in `learner_ranks` use `l_pg`.
        l_pg = dist.new_group(ranks=list(learner_ranks))
    return RLProcessGroups(
        placement="disaggregated",
        rank=rank,
        world_size=world_size,
        is_sampler=(rank == 0),
        is_learner=(rank in learner_ranks),
        learner_ranks=learner_ranks,
        learner_pg=l_pg if rank in learner_ranks else None,
        world_pg=w_pg,
    )


def emit_rl_receipt_file(
    out_dir: Path,
    *,
    spec: dict[str, Any],
    model: Any,
    step: int = 0,
    phase: str = "start",
    parent_use_ema: bool | None = None,
    lr: float | None = None,
    warmup_steps: int | None = None,
    prompts_sha256: str | None = None,
) -> dict[str, Any]:
    """Write a universal Stage 6/7 `receipt.json` capturing live QAT state and RL settings."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rl: Any = spec.get("rl") or {}
    if hasattr(rl, "to_raw_dict"):
        rl = rl.to_raw_dict()
    optim = spec.get("optim") if isinstance(spec.get("optim"), dict) else {}
    seed_cfg = spec.get("seeded_from") if isinstance(spec.get("seeded_from"), dict) else {}
    try:
        from nothingup.kernel import quant_train

        qat_raw = quant_train.qat_state(model)
    except Exception:  # noqa: BLE001
        qat_raw = {
            "enabled": False,
            "bits": None,
            "group_size": None,
            "scheme": None,
            "embeddings": None,
            "embeddings_rounded": False,
            "layers": 0,
            "missing": [],
        }
    eff_ema = parent_use_ema if parent_use_ema is not None else (
        bool(seed_cfg.get("use_ema")) if seed_cfg else None
    )
    eff_lr = float(lr) if lr is not None else (float(optim["lr"]) if optim.get("lr") is not None else None)
    eff_warmup = int(warmup_steps) if warmup_steps is not None else int(optim.get("warmup_steps") or 0)
    eff_sha = prompts_sha256 if prompts_sha256 is not None else rl.get("prompts_sha256")
    payload: dict[str, Any] = {
        "mode": str(rl.get("mode") or "grpo"),
        "phase": str(phase),
        "step": int(step),
        "parent_use_ema": eff_ema,
        "qat": {
            **qat_raw,
            "active": bool(qat_raw.get("enabled")),
            "embeddings": bool(qat_raw.get("embeddings")),
            "embeddings_rounded": bool(qat_raw.get("embeddings_rounded")),
            "missing": list(qat_raw.get("missing") or []),
        },
        "lr": eff_lr,
        "warmup_steps": eff_warmup,
        "prompts_sha256": eff_sha,
        "max_sequence_tokens": rl.get("max_sequence_tokens"),
        "max_turns": int(rl.get("max_turns") or 1),
        "ppo_epochs": int(rl.get("ppo_epochs") or 1),
        "dr_grpo": bool(rl.get("dr_grpo", True)),
        "simpo_beta": rl.get("simpo_beta"),
        "simpo_gamma": rl.get("simpo_gamma"),
    }
    tmp = out_dir / ".receipt.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(out_dir / "receipt.json")
    return payload


class RLVoyageRunner:
    """Preemption-safe driver for chartered RL voyages (`rl:` block in `RunSpec`)."""

    def __init__(
        self,
        *,
        spec: dict[str, Any],
        ckpt_root: Path,
        step_fn,
        get_weights_fn,
        set_weights_fn,
        get_opt_state_fn=None,
        set_opt_state_fn=None,
        ckpt_every: int = 25,
        every_minutes: float | None = None,
        receipt_fn=None,
        clock=time.monotonic,
        tokeniser_id: str = "",
        on_checkpoint_fn=None,
        is_main: bool = True,
        on_resume_fn=None,
    ):
        from nothingup.kernel import train_common

        rl: Any = spec.get("rl") or {}
        if hasattr(rl, "to_raw_dict"):
            rl = rl.to_raw_dict()
        self.spec = spec
        self.rl = rl
        self.ckpt_root = Path(ckpt_root)
        self.step_fn = step_fn
        self.get_weights_fn = get_weights_fn
        self.set_weights_fn = set_weights_fn
        self.get_opt_state_fn = get_opt_state_fn
        self.set_opt_state_fn = set_opt_state_fn
        self.total_steps = int(rl.get("steps", 600))
        self.mode = str(rl.get("mode", "grpo"))
        self.ckpt_every = max(1, int(ckpt_every))
        self.every_minutes = every_minutes if every_minutes is not None else train_common.checkpoint_minutes(spec)
        self.receipt_fn = receipt_fn
        self.clock = clock
        self.tokeniser_id = str(tokeniser_id)
        self.on_checkpoint_fn = on_checkpoint_fn
        self.is_main = bool(is_main)
        self.on_resume_fn = on_resume_fn

    def run(self, *, stop_after: int | None = None, should_stop=None) -> dict[str, Any]:
        step = 0
        prompt_cursor = 0
        policy_version = 0
        tokens_seen = 0
        last_metrics: dict[str, float] = {}

        prev = latest_rl_checkpoint(self.ckpt_root)
        if prev is not None:
            w, opt_w, st = load_rl_checkpoint(prev)
            self.set_weights_fn(w)
            if opt_w and self.set_opt_state_fn is not None:
                self.set_opt_state_fn(opt_w)
            step = st.step
            prompt_cursor = st.prompt_cursor
            policy_version = st.policy_version
            tokens_seen = st.tokens_seen
            last_metrics = st.metrics
            if self.on_resume_fn is not None:
                self.on_resume_fn(st)

        if self.receipt_fn is not None:
            self.receipt_fn(step, "start")

        interval_s = (
            float(self.every_minutes) * 60.0
            if (self.every_minutes is not None and float(self.every_minutes) > 0)
            else None
        )
        last_save_t = self.clock()
        last_saved_step = step

        limit = min(self.total_steps, step + stop_after) if stop_after is not None else self.total_steps
        stopped_by_sig = False
        while step < limit:
            if should_stop is not None and should_stop():
                stopped_by_sig = True
                break
            res = self.step_fn(step, prompt_cursor, policy_version)
            step += 1
            prompt_cursor = int(res.get("prompt_cursor", prompt_cursor + 1))
            policy_version = int(res.get("policy_version", policy_version + 1))
            tokens_seen = int(res.get("tokens_seen", tokens_seen))
            last_metrics = {k: float(v) for k, v in (res.get("metrics") or {}).items()}
            timed_due = interval_s is not None and (self.clock() - last_save_t) >= interval_s
            if self.is_main and (step % self.ckpt_every == 0 or timed_due or step == limit):
                saved = save_rl_checkpoint(
                    self.ckpt_root / f"step-{step}",
                    step=step,
                    prompt_cursor=prompt_cursor,
                    policy_version=policy_version,
                    rl_mode=self.mode,
                    model_weights=self.get_weights_fn(),
                    optimizer_state=self.get_opt_state_fn() if self.get_opt_state_fn is not None else None,
                    metrics=last_metrics,
                    tokeniser_id=self.tokeniser_id,
                    tokens_seen=tokens_seen,
                )
                last_save_t = self.clock()
                last_saved_step = step
                if self.on_checkpoint_fn is not None:
                    self.on_checkpoint_fn(step, saved)

        if self.is_main and stopped_by_sig and step > 0 and step != last_saved_step:
            saved = save_rl_checkpoint(
                self.ckpt_root / f"step-{step}",
                step=step,
                prompt_cursor=prompt_cursor,
                policy_version=policy_version,
                rl_mode=self.mode,
                model_weights=self.get_weights_fn(),
                optimizer_state=self.get_opt_state_fn() if self.get_opt_state_fn is not None else None,
                metrics=last_metrics,
                tokeniser_id=self.tokeniser_id,
                tokens_seen=tokens_seen,
            )
            if self.on_checkpoint_fn is not None:
                self.on_checkpoint_fn(step, saved)

        if self.receipt_fn is not None:
            self.receipt_fn(step, "final")

        return {
            "status": "finished" if (step >= self.total_steps and not stopped_by_sig) else "stopped",
            "step": step,
            "prompt_cursor": prompt_cursor,
            "policy_version": policy_version,
            "metrics": last_metrics,
        }


class BoundedStalenessBuffer:
    """Bounded-staleness rollout queue for disaggregated async RLVR (`staleness_max` policy lag cap)."""

    def __init__(self, staleness_max: int = 4) -> None:
        self.staleness_max = max(0, int(staleness_max))
        self._queue: list[tuple[int, dict[str, Any]]] = []
        self.accepted_count: int = 0
        self.dropped_stale_count: int = 0

    def put(self, policy_version: int, rollout_batch: dict[str, Any]) -> None:
        self._queue.append((int(policy_version), rollout_batch))

    def pop_fresh(self, learner_policy_version: int) -> tuple[dict[str, Any] | None, int]:
        """Return `(rollout_batch, staleness)` with `staleness <= staleness_max`, discarding older items."""
        while self._queue:
            ver, batch = self._queue.pop(0)
            staleness = max(0, int(learner_policy_version) - ver)
            if staleness <= self.staleness_max:
                self.accepted_count += 1
                return batch, staleness
            self.dropped_stale_count += 1
        return None, 0


def sync_policy_weights_nccl(
    model: torch.nn.Module,
    pg: RLProcessGroups,
    *,
    src_rank: int = 1,
) -> None:
    """Broadcast updated learner weights (`src_rank`) to sampler (`Rank 0`) across `world_pg`."""
    import torch.distributed as dist

    if pg.placement != "disaggregated" or pg.world_pg is None or not dist.is_initialized():
        return
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p.data, src=int(src_rank), group=pg.world_pg)


def _extract_rl_prompt_items(spec: dict[str, Any], prep, tok) -> list[dict[str, Any]]:
    """Load RL prompt items from `rl.prompts_path` if specified; refuse silent fallback on chartered voyages."""
    from nothingup.kernel import paths

    rl: Any = spec.get("rl") or {}
    if hasattr(rl, "to_raw_dict"):
        rl = rl.to_raw_dict()
    p_ref = rl.get("prompts_path") or rl.get("prompt_source")
    if p_ref:
        p = _fetch(str(p_ref)) if "://" in str(p_ref) else paths.resolve(str(p_ref))
        if p.exists():
            if want := rl.get("prompts_sha256"):
                got = hashlib.sha256(p.read_bytes()).hexdigest()
                if got != want:
                    raise ValueError(f"rl.prompts_path {p_ref} has sha256 {got[:16]}, the charter names {str(want)[:16]}")
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if rows:
                return rows
        if spec.get("chartered"):
            raise FileNotFoundError(f"chartered RL voyage rl.prompts_path not found or empty: {p_ref!r} -> {p}")
    elif spec.get("chartered"):
        raise ValueError(
            "chartered RL voyage requires an explicit rl.prompts_path (or rl.prompt_source); "
            "refusing silent book-slice fallback"
        )

    # Fallback for unchartered unit-test / smoke specs without an external prompt JSONL
    items: list[dict[str, Any]] = []
    from nothingup.kernel.protocols import get_hook

    shards_fn = get_hook("shards_mod")
    recipe_ids = list(getattr(prep, "recipe", None) or [])
    if shards_fn is not None and recipe_ids:
        shards_mod = shards_fn()
        for bid in recipe_ids[:8]:
            try:
                arr = np.asarray(shards_mod.load(tok.id, bid, tok), dtype=np.int64)
                step_w = 32
                for off in range(0, min(len(arr) - 8, 256), step_w):
                    p_ids = [int(x) for x in arr[off : off + 16].tolist()]
                    items.append({"id": f"{bid}:{off}", "prompt_ids": p_ids, "task": "format"})
            except Exception:  # noqa: BLE001
                continue
    if not items:
        eos = int(getattr(tok, "eos_id", 0))
        v = max(4, int(getattr(tok, "vocab_size", 64)))
        for i in range(8):
            items.append({"id": f"synth_{i}", "prompt_ids": [eos, (i + 1) % v, (i + 2) % v], "task": "format"})
    return items


def _fetch(uri: str) -> Path:
    """A training file at an address a rented box can read, brought down once."""
    from nothingup.kernel import object_store, paths

    base, name = uri.rsplit("/", 1)
    local = paths.data_dir() / "rl" / name
    if not local.exists():
        store = object_store.open_store(base)
        if store is None:
            raise FileNotFoundError(f"no object store for {base}")
        local.parent.mkdir(parents=True, exist_ok=True)
        store.download_file(name, local)
    return local


def _simpo_pairs(items: list[dict], cursor: int, count: int) -> list[dict]:
    """The next `count` pairs in file order. A pair with a missing side is an error, never filled in."""
    pairs = []
    for k in range(count):
        it = items[(cursor + k) % len(items)]
        pair = {"prompt": it.get("prompt") or it.get("ask"), "chosen": it.get("chosen"), "rejected": it.get("rejected")}
        if not all(pair.values()):
            raise ValueError(f"SimPO pair {(cursor + k) % len(items)} is missing its prompt, chosen or rejected text")
        pairs.append(pair)
    return pairs


def _write_rl_receipt(spec, rid, rec, log, *, model, opt, prep, start_step, total_steps, lr, parent, resumed_from,
                      ppo_epochs):  # fmt: skip
    """The receipt of an RL stage, before its first step; a mismatch stops it (an old run resuming is warned)."""
    from nothingup.kernel import receipt, train_common

    live = receipt.build_receipt(
        spec, model=model, master=None, opt=opt, muon=None, muon_keys=set(), stream=None, prep=prep,
        lr_fn=lambda _step: lr, total_steps=total_steps, start_step=start_step, parent_checkpoint=parent,
        resumed_from=resumed_from, rl={"ppo_epochs": int(ppo_epochs)},
    )  # fmt: skip
    problems = receipt.compare_receipt(live, spec)
    if problems and train_common.legacy_resume_allowed(spec, rec):
        live["legacy_mismatches"] = problems
        log("WARNING: existing run resumes with a receipt mismatch: " + "; ".join(problems))
    elif problems:
        why = "trainer receipt does not match the launch spec: " + "; ".join(problems)
        train_common.alert(log, "refused", f"run {rid[:12]}: {why}")
        receipt.record_receipt(rec, rid, start_step, live)
        raise receipt.ReceiptMismatch(why)
    log(f"receipt: {receipt.record_receipt(rec, rid, start_step, live)[:16]} at step {start_step}")


def parent_checkpoint(spec: dict[str, Any], rid: str, log=None, *, ignore_resume: bool = False) -> Path | None:
    """The `seeded_from` checkpoint a fresh RL run starts from; None when the spec names none or the run is
    resuming its own (unless `ignore_resume=True`, used to anchor `CpuStreamedRef` to the true parent weights!).
    A named parent that is not here stops the run: it must not train from random weights."""
    from nothingup.kernel import seed_parent
    from nothingup.kernel import train_mlx as T

    seed = spec.get("seeded_from")
    if not (isinstance(seed, dict) and seed.get("run")):
        return None
    if not ignore_resume and T.latest_checkpoint(rid) is not None:
        return None
    src = seed_parent.seed_rows(seed, "seeded_from", log)["run_id"]  # a stage name or a run id
    step = seed.get("step")
    ckpt = T.checkpoint_root(src) / f"step-{int(step)}" if step is not None else T.latest_checkpoint(src)
    if ckpt is None or not (ckpt / "model.safetensors").exists():
        raise LookupError(f"seeded_from: no checkpoint of {seed['run']} (run {src[:12]}) is here to start from")
    return ckpt


def _effective_rl_qat_cfg(spec: dict[str, Any]) -> Any:
    """Resolve effective QAT config for chartered RL voyages.

    If ``phases`` is a non-empty list whose first dict contains ``"qat"``
    (even ``None`` or ``False``), return ``phases[0]["qat"]``. Otherwise fall
    back to ``optim.qat``.
    """
    phases = spec.get("phases")
    if isinstance(phases, list) and phases and isinstance(phases[0], dict) and "qat" in phases[0]:
        return phases[0]["qat"]
    optim = spec.get("optim")
    return optim.get("qat") if isinstance(optim, dict) else None


def _resolve_rl_lr_schedule(
    spec: dict[str, Any],
    optim_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Resolve live LR warmup and decay schedule parameters for chartered RL voyages.

    Reads `optim.warmup_steps`, `optim.schedule` / `phases[0].schedule` (`"cosine"`, `"linear"`,
    `"constant"`), `phases[0].lr_scale` (default `[1.0, 1.0]` when unset so legacy specs stay
    constant), and `rl.steps`.
    """
    phases = spec.get("phases")
    phase0 = phases[0] if isinstance(phases, list) and phases and isinstance(phases[0], dict) else {}
    warmup_steps = max(0, int(optim_cfg.get("warmup_steps") or 0))
    total_steps = max(1, int(rl_cfg.get("steps", 600)))
    raw_sched = optim_cfg.get("schedule") or phase0.get("schedule")
    schedule = str(raw_sched or "constant").strip().lower()
    if schedule not in ("cosine", "linear", "constant"):
        schedule = "constant"

    raw_scale = phase0.get("lr_scale")
    if isinstance(raw_scale, (list, tuple)) and len(raw_scale) == 2:
        start_scale, end_scale = float(raw_scale[0]), float(raw_scale[1])
    elif isinstance(raw_scale, (int, float)):
        start_scale = end_scale = float(raw_scale)
    elif optim_cfg.get("min_lr_ratio") is not None and raw_sched is not None and schedule in ("cosine", "linear"):
        start_scale, end_scale = 1.0, float(optim_cfg["min_lr_ratio"])
    else:
        start_scale, end_scale = 1.0, 1.0

    return {
        "warmup_steps": warmup_steps,
        "total_steps": total_steps,
        "schedule": schedule,
        "start_scale": start_scale,
        "end_scale": end_scale,
    }


def rl_lr_at(
    step_idx: int,
    *,
    base_lr: float,
    total_steps: int,
    warmup_steps: int = 0,
    schedule: str = "constant",
    start_scale: float = 1.0,
    end_scale: float = 1.0,
) -> float:
    """Compute per-step RL learning rate with optional linear warmup and cosine/linear decay."""
    import math

    base = float(base_lr)
    warm = max(0, int(warmup_steps))
    total = max(1, int(total_steps))
    s0, s1 = float(start_scale), float(end_scale)
    if warm > 0 and step_idx < warm:
        return base * s0 * ((step_idx + 1) / float(max(1, warm)))
    sched = str(schedule or "constant").strip().lower()
    if sched == "constant" or s0 == s1:
        return base * s0
    denom = max(1, (total - 1) - warm)
    progress = min(1.0, max(0.0, (step_idx - warm) / float(denom)))
    if sched == "cosine":
        scale = s1 + (s0 - s1) * 0.5 * (1.0 + math.cos(math.pi * progress))
    elif sched == "linear":
        scale = s0 + (s1 - s0) * progress
    else:
        scale = s0
    return base * scale


def _set_optimizer_lr(opt: Any, lr: float) -> None:
    """Update learning rate on every param group of `opt` and any wrapped inner optimizer, preserving `lr_scale`."""
    val = float(lr)
    seen_groups: set[int] = set()
    for target in (opt, getattr(opt, "inner", None), getattr(opt, "optimizer", None)):
        if target is None:
            continue
        groups = getattr(target, "param_groups", None)
        if groups:
            for g in groups:
                if id(g) not in seen_groups:
                    seen_groups.add(id(g))
                    g["lr"] = val * float(g.get("lr_scale", 1.0))


def _wants_multi_turn(batch_items: list[dict[str, Any]], max_turns: int) -> bool:
    """True when any item in the batch requires interactive multi-turn tool rollouts."""
    return max_turns > 1 and any(
        it.get("expected_tool")
        or it.get("expected_calls")
        or it.get("tool_mocks")
        or str(it.get("task") or it.get("task_type") or "").lower()
        in (
            "tools",
            "multi_turn_tools",
            "js",
            "js_assisted_math",
            "policy_stateful_tools",
            "stateful_multiturn_env",
        )
        for it in batch_items
    )


def resolve_rl_max_new(ctx: int, rl: dict[str, Any]) -> int:
    """Resolve RL rollout `max_new` completion token cap without truncating `<think>` budgets."""
    raw_max_comp = rl.get("max_completion_tokens")
    if raw_max_comp is not None:
        return min(max(8, ctx // 2), int(raw_max_comp))
    raw_think = rl.get("max_think_tokens")
    think_budget = int(raw_think) if raw_think is not None else 100
    return min(max(8, ctx // 2), max(256, think_budget + 256))


def resolve_item_think_cap(item: dict[str, Any], cfg: Any, rl: dict[str, Any]) -> int | None:
    """Resolve per-item `<think>` cap, preserving explicit `0` for Tier-0 reflex items."""
    item_think_cap = item.get("max_think_tokens")
    if item_think_cap is not None and int(item_think_cap) >= 0:
        return int(item_think_cap)
    if rl.get("max_think_tokens") is not None:
        return int(cfg.max_think_tokens)
    return None


def run_chartered_rl_voyage(
    spec: dict[str, Any],
    prep,
    rec: Any,
    buf,
    stop_after: int | None,
    log,
    dist_ctx,
) -> dict[str, Any]:
    """Execute a full chartered `rl:` voyage (`rft`, `grpo`, `simpo`, `rft_then_grpo`) inside `train_torch`."""
    import time

    from nothingup.kernel import execution as execution_mod
    from nothingup.kernel import grpo_torch, paths, protocols, simpo_torch, train_common
    from nothingup.kernel import train_mlx as T
    from nothingup.kernel.step_torch import (
        _maybe_pull_cloud_checkpoint,
        _maybe_pull_seed_cloud_checkpoint,
        build_model,
        compute_dtype,
        hardware,
        load_flat,
        set_weights,
        start_qat,
        weights_with_state,
    )

    rid = T.run_id(spec)
    log = log or (T.Log(paths.runs_dir() / f"{rid}.log") if dist_ctx.is_main else (lambda *_a: None))
    buf.log = log
    o = spec["optim"]
    m = spec["model"]
    rl: Any = spec["rl"]
    if hasattr(rl, "to_raw_dict"):
        rl = rl.to_raw_dict()

    tok = prep.tokeniser
    ctx = int(m.get("context") or 2048)
    precision = str(o.get("precision") or "bf16")
    from nothingup.kernel import distributed

    dev = distributed.device_for(dist_ctx)
    raw_model = build_model(spec, tok.vocab_size, dev)
    counts = raw_model.parameter_counts()
    exec_profile = execution_mod.resolve_execution_profile(
        spec,
        world_size=dist_ctx.world_size,
        total_params=int(counts.get("total") or 0),
    )

    from nothingup.kernel import object_store

    cloud_store = object_store.open_store() if dist_ctx.is_main else None
    if T.latest_checkpoint(rid) is None and cloud_store is not None:
        _maybe_pull_cloud_checkpoint(rid, cloud_store, log)
        _maybe_pull_seed_cloud_checkpoint(spec.get("seeded_from"), cloud_store, log)
    if dist_ctx.is_distributed:
        distributed.barrier(dist_ctx)  # every card reads what the main card has just pulled

    _ck = spec.get("checkpoint") or {}
    ckpt_uploader = (
        object_store.AsyncCheckpointUploader(
            cloud_store,
            rid,
            log=log,
            keep_last=_ck.get("cloud_keep_last"),
            keep_every=int(_ck.get("keep_every") or 0),
        )
        if cloud_store is not None
        else None
    )

    if dist_ctx.is_distributed and dist_ctx.world_size > 1:
        raise RuntimeError(
            "multi-GPU chartered RL is not yet synchronized (no DDP/all-reduce on policy gradients); "
            "run on world_size=1 until distributed RL gradient sync is wired"
        )
    # the stage it continues from, before the weights take the training precision
    # Always resolve the true `seeded_from` parent for the KL reference wrapper even on resume!
    parent_for_ref = parent_checkpoint(spec, rid, log, ignore_resume=True)
    parent = parent_checkpoint(spec, rid, log)
    if parent_for_ref is not None:
        flat_seed = {
            k: torch.from_numpy(v.astype(np.float32)).to(dev)
            for k, v in load_flat(parent_for_ref / "model.safetensors").items()
        }
        set_weights(raw_model, flat_seed)
        if parent is not None:
            log(f"chartered RL seeded from {parent}")
        else:
            log(f"chartered RL resume: anchored KL reference to parent {parent_for_ref}")

    raw_model.to(compute_dtype(precision))
    ckpt_root = T.checkpoint_root(rid)
    qat_cfg = _effective_rl_qat_cfg(spec)
    log(f"RL QAT resolved: {qat_cfg}")
    if qat_cfg:  # before the first sample: generation, scoring and the update all read the rounded weights
        start_qat(raw_model, qat_cfg, 0, log)

    from nothingup.kernel import pocket_rl

    total_params = int(counts.get("total") or 0)
    pocket_cfg = pocket_rl.resolve_pocket_rl_config(
        spec,
        total_params=total_params,
        seed=int(spec.get("seed") or 42),
    )
    raw_lr = o.get("lr")
    lr = (
        float(raw_lr)
        if raw_lr is not None
        else (pocket_rl.DEFAULT_POCKET_LR if pocket_cfg.optim_mode == "pocket" else 1e-5)
    )
    betas_raw = o.get("betas") or [0.9, 0.95]
    betas = (float(betas_raw[0]), float(betas_raw[1]))
    wd = float(o.get("weight_decay") if o.get("weight_decay") is not None else 0.01)
    post_opt = grpo_torch.build_post_train_optimizer(
        raw_model,
        spec,
        lr=lr,
        betas=betas,
        weight_decay=wd,
        total_params=total_params,
        seed=int(spec.get("seed") or 42),
    )
    if pocket_cfg.optim_mode == "pocket":
        mem_b = post_opt.memory_breakdown_bytes()  # type: ignore[attr-defined]
        log(
            f"chartered RL optimizer: PocketRL (actgra_rank={pocket_cfg.actgra_rank}, "
            f"refit_every={pocket_cfg.actgra_refit_every}, remainder={pocket_cfg.remainder_bits}-bit, "
            f"persistent={mem_b['persistent_bytes'] / (1024**3):.2f} GiB)"
        )

    mode = str(rl.get("mode", "grpo"))
    kl_beta = float(rl.get("kl_beta", 0.01))
    simpo_ref_kl_beta = float(rl.get("ref_kl_beta") or 0.0)
    simpo_loss_mode = str(rl.get("loss_mode") or "auto").strip().lower()
    if mode == "simpo":
        simpo_needs_ref = (simpo_ref_kl_beta > 0.0) or (simpo_loss_mode in ("kl_dpo", "apo_zero"))
        ref_wrapper = grpo_torch.CpuStreamedRef(raw_model) if simpo_needs_ref else None
    else:
        simpo_needs_ref = False
        ref_wrapper = grpo_torch.CpuStreamedRef(raw_model) if kl_beta > 0.0 else None
    pg = build_rl_process_groups(
        spec,
        rank=dist_ctx.rank,
        world_size=dist_ctx.world_size,
        init_nccl_subgroups=dist_ctx.is_distributed,
    )

    verifier_bundle: dict[str, Any] = {}
    vf_fn = protocols.get_hook("rl_verifier_factory")
    if vf_fn is not None:
        verifier_bundle = vf_fn()
    sandbox = verifier_bundle.get("sandbox")
    verifier_reg = verifier_bundle.get("registry")
    tool_exec = verifier_reg.execute_one if verifier_reg is not None else None

    items = _extract_rl_prompt_items(spec, prep, tok)
    prompt_ids_all: list[list[int]] = []
    for it in items:
        if "prompt_ids" in it and isinstance(it["prompt_ids"], list):
            prompt_ids_all.append([int(x) for x in it["prompt_ids"]])
        else:
            txt = str(it.get("prompt") or it.get("ask") or it.get("question") or "")
            enc = list(tok.encode(txt))
            prompt_ids_all.append(enc if enc else [int(getattr(tok, "eos_id", 0))])

    diff_queue = grpo_torch.DifficultyPromptQueue(items, seed=int(spec.get("seed") or 42))
    raw_end_ids = list(tok.encode("<end>")) if hasattr(tok, "encode") else []
    # Never split a multi-token `<end>` string into constituent characters like {<, end, >}.
    end_ids = {int(raw_end_ids[0])} if len(raw_end_ids) == 1 else set()
    pad_id = int(getattr(tok, "eos_id", 0))
    max_new = resolve_rl_max_new(ctx, rl)
    group_size = int(rl.get("group_size", 16))
    max_turns = int(rl.get("max_turns", 3))
    sync_weights_every = max(1, int(rl.get("sync_weights_every", 2)))
    staleness_buf = BoundedStalenessBuffer(staleness_max=int(rl.get("staleness_max", 4)))
    sampler_policy_ver = 0
    cfg = grpo_torch.GRPOConfig(
        group_size=group_size,
        temperature=float(rl.get("temperature") or 0.8),
        max_new=max_new,
        clip_eps=float(rl.get("clip_eps", 0.2)),
        clip_eps_high=float(rl.get("clip_eps_high", 0.28)),
        kl_beta=kl_beta,
        ppo_epochs=int(rl.get("ppo_epochs") or 1),
        lr=lr,
        grad_clip=float(o.get("grad_clip") or 1.0),
        dr_grpo=bool(rl.get("dr_grpo", True)),
        filter_zero_var=bool(rl.get("filter_zero_var", True)),
        tis_cap=float(rl.get("tis_cap", 4.0)),
        include_stop_token=True,
        max_think_tokens=int(rl.get("max_think_tokens", 100)),
        think_overflow_penalty=float(rl.get("think_overflow_penalty", 0.25)),
        think_loop_penalty=float(rl.get("think_loop_penalty", 0.35)),
        think_mode=(str(rl["think_mode"]) if rl.get("think_mode") is not None else None),
        unnecessary_think_penalty=float(rl.get("unnecessary_think_penalty", 0.12)),
        concise_efficiency_bonus=float(rl.get("concise_efficiency_bonus", 0.04)),
        gspo=bool(rl.get("gspo", False)),
        dynamic_sampling=bool(rl.get("dynamic_sampling", False)),
        dynamic_sampling_max_rounds=int(rl.get("dynamic_sampling_max_rounds") or 3),
        opd_alpha=float(rl.get("opd_alpha") or 0.0),
        opd_mode=str(rl.get("opd_mode") or "reverse_kl"),
    )

    def _reward_for_item(item: dict[str, Any], comp_ids: list[int], stopped: bool) -> float:
        clean_ids = [t_id for t_id in comp_ids if t_id not in end_ids]
        text = tok.decode(clean_ids) if hasattr(tok, "decode") else ""
        if item.get("task") == "format" and not (item.get("answer") or item.get("gold") or item.get("expected_tool")):
            # Deterministic varied verifiable reward on completion diversity & clean stop
            return (0.6 if stopped else 0.1) + 0.4 * min(1.0, len(set(clean_ids)) / 4.0)
        eff_think_cap = resolve_item_think_cap(item, cfg, rl)
        eff_item = item
        for pen_k in ("repeat_call_penalty", "extra_call_penalty", "extra_key_penalty"):
            if rl.get(pen_k) is not None and item.get(pen_k) is None:
                if eff_item is item:
                    eff_item = dict(item)
                eff_item[pen_k] = float(rl[pen_k])
        return grpo_torch.composite_reward(
            eff_item,
            text,
            stopped,
            task=str(item.get("task") or item.get("task_type") or "auto"),
            sandbox=sandbox,
            max_think_tokens=eff_think_cap,
            think_overflow_penalty=cfg.think_overflow_penalty,
            think_loop_penalty=cfg.think_loop_penalty,
            think_mode=cfg.think_mode,
            unnecessary_think_penalty=cfg.unnecessary_think_penalty,
            concise_efficiency_bonus=cfg.concise_efficiency_bonus,
        )

    prev_ckpt = latest_rl_checkpoint(ckpt_root)
    start_step = 0
    tokens_seen = 0
    if prev_ckpt is not None:
        raw_st = json.loads((prev_ckpt / "state.json").read_text(encoding="utf-8"))
        start_step = int(raw_st.get("step", 0))
        tokens_seen = int(raw_st.get("tokens_seen", 0))

    if dist_ctx.is_main:
        rec.run(
            {
                "run_id": rid,
                "name": spec.get("name", rid[:12]),
                "status": "running",
                "started": T.now(),
                "hardware": hardware(dev),
                "total_params": counts.get("total", 0),
                "commit": T.git_commit(),
            }
        )
        machine_payload = {
            **exec_profile.to_machine_artifact(),
            "rl_optim": {
                "optim_mode": pocket_cfg.optim_mode,
                "actgra_rank": pocket_cfg.actgra_rank if pocket_cfg.optim_mode == "pocket" else 0,
                "actgra_refit_every": pocket_cfg.actgra_refit_every if pocket_cfg.optim_mode == "pocket" else 0,
                "remainder_bits": pocket_cfg.remainder_bits if pocket_cfg.optim_mode == "pocket" else 0,
            },
        }
        rec.artifact(rid, start_step, "machine", "", "", json.dumps(machine_payload))
        _write_rl_receipt(
            spec, rid, rec, log, model=raw_model, opt=post_opt, prep=prep, start_step=start_step,
            total_steps=int(rl.get("steps", 600)), lr=lr, parent=parent, resumed_from=prev_ckpt,
            ppo_epochs=cfg.ppo_epochs,
        )  # fmt: skip

    batch_groups = max(1, min(len(items), int(o.get("batch_tokens") or 1024) // max(1, ctx)))
    per_step_drills = int(rl.get("prompts_per_step") or batch_groups)
    tokens_seen = 0
    t_voyage0 = time.time()
    stop_flag = T.stop_flag()

    # Optional cold-start RFT pass before Dr.GRPO when `mode == "rft_then_grpo"` at step 0
    if mode == "rft_then_grpo" and start_step == 0:
        rft_n = min(4, len(prompt_ids_all))
        rft_prompts = prompt_ids_all[:rft_n]
        accepted = grpo_torch.rft_sample_and_filter(
            raw_model,
            tok,
            rft_prompts,
            lambda pi, c_ids, done: _reward_for_item(items[pi], c_ids, done),
            context=ctx,
            n_samples=max(2, min(8, group_size)),
            max_new=max_new,
            stop_ids=end_ids,
            min_reward=0.5,
            pad_id=pad_id,
        )
        if accepted:
            raw_model.train()
            post_opt.zero_grad()
            lp_rft, mask_rft = grpo_torch.batched_completion_logps(
                raw_model,
                [a["prompt_ids"] for a in accepted],
                [a["completion_ids"] for a in accepted],
                ctx,
                pad_id=pad_id,
                no_grad=False,
            )
            rft_loss = -(lp_rft * mask_rft).sum() / torch.clamp(mask_rft.sum(), min=1.0)
            rft_loss.backward()
            post_opt.clip_grad_norm_(cfg.grad_clip)
            post_opt.step()
            log(f"chartered RFT warm-start: {len(accepted)} trajectories accepted, loss={float(rft_loss.item()):.4f}")

    ckpt_every = int((spec.get("checkpoint") or {}).get("every_steps") or 25)
    lr_sched = _resolve_rl_lr_schedule(spec, o, rl)

    def _step_fn(step_idx: int, prompt_cursor: int, policy_version: int) -> dict[str, Any]:
        nonlocal tokens_seen, sampler_policy_ver
        t0 = time.time()
        cur_lr = rl_lr_at(step_idx, base_lr=lr, **lr_sched)
        _set_optimizer_lr(post_opt, cur_lr)
        if mode == "simpo":
            per_step = int(rl.get("prompts_per_step") or batch_groups)
            pairs = _simpo_pairs(items, prompt_cursor, per_step)
            limit = min(int(rl.get("max_sequence_tokens") or min(512, ctx)), ctx)
            whole = simpo_torch.encode_pairs(pairs, tok, max_length=10**9)
            if spec.get("chartered") and (long := max((len(p) + max(len(c), len(r)) for p, c, r in whole), default=0)) > limit:
                raise ValueError(f"a SimPO pair is {long} tokens; rl.max_sequence_tokens allows {limit} and none is cut")
            enc_pairs = simpo_torch.encode_pairs(pairs, tok, max_length=limit)
            raw_sft_alpha = rl.get("sft_alpha")
            sft_alpha = (
                float(raw_sft_alpha) if raw_sft_alpha is not None else simpo_torch.SimPOConfig.sft_alpha
            )
            nll_anchor_coef = float(rl.get("nll_anchor_coef") or 0.0)
            raw_dn_scale = o.get("deltanet_decay_lr_scale")
            dn_scale = float(raw_dn_scale) if raw_dn_scale is not None else 1.0
            raw_mhc_scale = o.get("mhc_routing_lr_scale")
            mhc_scale = float(raw_mhc_scale) if raw_mhc_scale is not None else 1.0
            s_cfg = simpo_torch.SimPOConfig(
                lr=cur_lr, max_length=limit, batch_size=len(pairs),
                beta=float(rl.get("simpo_beta") or 2.0), gamma=float(rl.get("simpo_gamma", 0.5) or 0.0),
                sft_alpha=sft_alpha,
                nll_anchor_coef=nll_anchor_coef,
                ref_kl_beta=simpo_ref_kl_beta,
                loss_mode=simpo_loss_mode,
                deltanet_decay_lr_scale=dn_scale,
                mhc_routing_lr_scale=mhc_scale,
            )  # fmt: skip
            # in micro-batches, each weighted by its share, so a large step fits in memory
            chunk = max(1, int(o.get("micro_batch") or 0) // limit) if o.get("micro_batch") else 8
            ref_c_all = None
            ref_r_all = None
            if ref_wrapper is not None and simpo_needs_ref and enc_pairs:
                all_p = [p for p, _, _ in enc_pairs]
                all_c = [c for _, c, _ in enc_pairs]
                all_r = [r for _, _, r in enc_pairs]
                ref_c_all = simpo_torch.ref_length_normalized_logp(
                    ref_wrapper, raw_model, all_p, all_c, ctx, micro_batch=chunk, pad_id=pad_id
                )
                ref_r_all = simpo_torch.ref_length_normalized_logp(
                    ref_wrapper, raw_model, all_p, all_r, ctx, micro_batch=chunk, pad_id=pad_id
                )
            raw_model.train()
            post_opt.zero_grad()
            loss_sum, acc_sum, kl_sum, tok_used = 0.0, 0.0, 0.0, 0
            for at in range(0, len(enc_pairs), chunk):
                part = enc_pairs[at : at + chunk]
                part_p = [p for p, _, _ in part]
                part_c = [c for _, c, _ in part]
                part_r = [r for _, _, r in part]
                ref_c_lp = ref_c_all[at : at + chunk] if ref_c_all is not None else None
                ref_r_lp = ref_r_all[at : at + chunk] if ref_r_all is not None else None
                c_lp = simpo_torch.length_normalized_logp(raw_model, part_p, part_c, ctx, pad_id=pad_id)
                r_lp = simpo_torch.length_normalized_logp(raw_model, part_p, part_r, ctx, pad_id=pad_id)
                loss_t, st = simpo_torch.simpo_loss(
                    c_lp, r_lp, s_cfg, ref_chosen_lp=ref_c_lp, ref_rejected_lp=ref_r_lp
                )
                share = len(part) / len(enc_pairs)
                (loss_t * share).backward()
                loss_sum += float(st["loss"]) * share
                acc_sum += float(st["reward_acc"]) * share
                kl_sum += float(st.get("dpo_kl", 0.0)) * share
                tok_used += sum(len(c) + len(r) for _, c, r in part)
            gn = float(post_opt.clip_grad_norm_(cfg.grad_clip).item()) if enc_pairs else 0.0
            if enc_pairs:
                if not (math.isfinite(loss_sum) and math.isfinite(gn)):
                    log(f"step {step_idx + 1}: skipping SimPO update due to non-finite loss={loss_sum} grad_norm={gn}")
                else:
                    post_opt.step()
            tok_used = max(1, tok_used)
            metrics = {
                "loss": loss_sum, "lr": cur_lr, "grad_norm": gn, "rl/reward_mean": acc_sum, "rl/kl": kl_sum,
                "rl/zero_advantage_frac": 0.0, "rl/sampler_learner_kl": 0.0, "rl/sampler_learner_max_abs_diff": 0.0,
                "rl/mean_completion_tokens": float(tok_used / max(1, 2 * len(enc_pairs))),
            }  # fmt: skip
        elif mode == "rft":
            b_indices = [
                (prompt_cursor + i) % max(1, len(items)) for i in range(min(per_step_drills, max(1, len(items))))
            ]
            b_prompts = [prompt_ids_all[idx] for idx in b_indices]
            accepted = grpo_torch.rft_sample_and_filter(
                raw_model,
                tok,
                b_prompts,
                lambda pi, c_ids, done: _reward_for_item(items[b_indices[pi]], c_ids, done),
                context=ctx,
                n_samples=max(2, min(8, group_size)),
                max_new=max_new,
                stop_ids=end_ids,
                min_reward=float(rl.get("min_reward", 0.5)),
                pad_id=pad_id,
            )
            loss_val, gn = 0.0, 0.0
            tok_used = 0
            if accepted:
                raw_model.train()
                post_opt.zero_grad()
                lp_rft, mask_rft = grpo_torch.batched_completion_logps(
                    raw_model,
                    [a["prompt_ids"] for a in accepted],
                    [a["completion_ids"] for a in accepted],
                    ctx,
                    pad_id=pad_id,
                    no_grad=False,
                )
                rft_loss = -(lp_rft * mask_rft).sum() / torch.clamp(mask_rft.sum(), min=1.0)
                loss_val = float(rft_loss.item())
                tok_used = max(1, int(mask_rft.sum().item()))
                if rft_loss.requires_grad and math.isfinite(loss_val):
                    rft_loss.backward()
                    gn = float(post_opt.clip_grad_norm_(cfg.grad_clip).item())
                    if math.isfinite(gn):
                        post_opt.step()
                    else:
                        log(f"step {step_idx + 1}: skipping RFT update due to non-finite grad_norm={gn}")
                else:
                    log(f"step {step_idx + 1}: skipping RFT update due to non-finite loss={loss_val}")
            tok_used = max(1, tok_used)
            metrics = {
                "loss": loss_val,
                "lr": cur_lr,
                "grad_norm": gn,
                "rl/reward_mean": float(len(accepted)) / max(1, len(b_prompts)),
                "rl/kl": 0.0,
                "rl/accepted": float(len(accepted)),
                "rl/zero_advantage_frac": 0.0,
                "rl/sampler_learner_kl": 0.0,
                "rl/sampler_learner_max_abs_diff": 0.0,
                "rl/mean_completion_tokens": float(tok_used / max(1, len(accepted))),
            }
        else:
            sampled_indices = diff_queue.next_indices(step_idx, per_step_drills)
            if pg.placement == "disaggregated":
                staleness_buf.put(sampler_policy_ver, {"indices": sampled_indices})
                popped, staleness = staleness_buf.pop_fresh(policy_version)
                b_indices = list(popped["indices"]) if popped is not None else sampled_indices
            else:
                b_indices = sampled_indices
                staleness = 0
            b_prompts = [prompt_ids_all[idx] for idx in b_indices]
            group_rewards: dict[int, list[float]] = {i: [] for i in range(len(b_indices))}

            def _batch_reward(local_pi: int, c_ids: list[int], done: bool) -> float:
                r_val = _reward_for_item(items[b_indices[local_pi]], c_ids, done)
                group_rewards[local_pi].append(r_val)
                return r_val

            batch_items = [items[i] for i in b_indices]
            wants_multi_turn = _wants_multi_turn(batch_items, max_turns)
            batch_tool_exec = (
                grpo_torch.PerItemToolExecutor(batch_items, sandbox=sandbox, fallback=tool_exec)
                if wants_multi_turn
                else None
            )

            st = grpo_torch.grpo_step_torch(
                raw_model,
                ref_wrapper,
                cast_opt(post_opt),
                b_prompts,
                _batch_reward,
                cfg,
                context=ctx,
                stop_ids=end_ids,
                seed=int(spec.get("seed") or 42) + step_idx * 997,
                pad_id=pad_id,
                tok=tok,
                tool_executor=batch_tool_exec,
                max_turns=max_turns,
                staleness=staleness,
            )
            for local_pi, g_idx in enumerate(b_indices):
                if group_rewards[local_pi]:
                    diff_queue.record(g_idx, group_rewards[local_pi])
            tok_used = max(1, int(st.get("tokens") or (len(b_prompts) * group_size)))
            metrics = {
                "loss": float(st["loss"]),
                "lr": cur_lr,
                "rl/kl": float(st["kl"]),
                "rl/clip_frac": float(st["clip_frac"]),
                "rl/reward_mean": float(st["reward_mean"]),
                "rl/reward_std": float(st["reward_std"]),
                "rl/zero_advantage_frac": float(st["zero_advantage_frac"]),
                "rl/sampler_learner_max_abs_diff": float(st["sampler_learner_max_abs_diff"]),
                "rl/sampler_learner_kl": float(st["sampler_learner_kl"]),
                "rl/mean_completion_tokens": float(st["mean_len"]),
                "rl/staleness": float(staleness),
            }

        if (step_idx + 1) % sync_weights_every == 0:
            sync_policy_weights_nccl(raw_model, pg)
            sampler_policy_ver = policy_version + 1

        tokens_seen += tok_used
        dt = max(1e-6, time.time() - t0)
        step_row = {
            **train_common.step_vals(metrics["loss"], cur_lr, dt, tok_used, tokens_seen),
            **metrics,
        }
        if dist_ctx.is_main:
            buf.add(rid, step_idx + 1, step_row)
        return {
            "prompt_cursor": (prompt_cursor + (per_step if mode == "simpo" else per_step_drills)) % max(1, len(items)),
            "policy_version": policy_version + 1,
            "tokens_seen": tokens_seen,
            "metrics": metrics,
        }

    def cast_opt(o_in: Any) -> torch.optim.Optimizer:
        return o_in

    def _on_ckpt(step_saved: int, saved_path: Path) -> None:
        if dist_ctx.is_main:
            buf.flush(strict=True)
            rec.artifact(rid, step_saved, "checkpoint", str(saved_path), "", "")
            if ckpt_uploader is not None:
                ckpt_uploader.enqueue(saved_path)

    def _write_receipt_file(step_val: int, phase_name: str) -> None:
        if dist_ctx.is_main:
            emit_rl_receipt_file(
                ckpt_root,
                spec=spec,
                model=raw_model,
                step=step_val,
                phase=phase_name,
                parent_use_ema=(
                    bool((spec.get("seeded_from") or {}).get("use_ema"))
                    if isinstance(spec.get("seeded_from"), dict)
                    else None
                ),
                lr=lr,
                warmup_steps=int(o.get("warmup_steps") or 0),
                prompts_sha256=rl.get("prompts_sha256"),
            )

    try:
        with execution_mod.activate_profile(exec_profile):
            runner = RLVoyageRunner(
                spec=spec,
                ckpt_root=ckpt_root,
                step_fn=_step_fn,
                # the weights and the state that is not a weight (an expert routing bias): set_weights reads both back
                get_weights_fn=lambda: weights_with_state(raw_model),
                set_weights_fn=lambda w: set_weights(raw_model, {k: v.to(dev) for k, v in w.items()}),
                get_opt_state_fn=post_opt.master_tensors,
                set_opt_state_fn=post_opt.load_master_tensors,
                ckpt_every=ckpt_every,
                every_minutes=train_common.checkpoint_minutes(spec),
                receipt_fn=_write_receipt_file,
                tokeniser_id=tok.id,
                on_checkpoint_fn=_on_ckpt,
                is_main=dist_ctx.is_main,
            )
            outcome = runner.run(
                stop_after=stop_after,
                should_stop=lambda: getattr(stop_flag, "signal", None) is not None,
            )
        if dist_ctx.is_main:
            buf.flush(strict=True)
        wall = time.time() - t_voyage0
        if outcome["status"] == "finished":
            done = train_common.end_finished(
                rid, rec, log, step=int(outcome["step"]), tokens_seen=tokens_seen, wall=wall, main=dist_ctx.is_main
            )
            return {**done, "rl_mode": mode}
        if stop_after is not None and int(outcome["step"]) < int(rl.get("steps", 600)):
            return {"run_id": rid, "step": int(outcome["step"]), "status": "running", "rl_metrics": outcome["metrics"]}
        return train_common.end_stopped(
            rid,
            rec,
            log,
            step=int(outcome["step"]),
            signal=getattr(stop_flag, "signal", "stopped"),
            tokens_seen=tokens_seen,
            wall=wall,
            checkpoint=f"step-{outcome['step']}",
            main=dist_ctx.is_main,
        )
    finally:
        if ckpt_uploader is not None:
            ckpt_uploader.flush()
            ckpt_uploader.close()
        post_opt.close()
        if verifier_reg is not None:
            verifier_reg.close()
