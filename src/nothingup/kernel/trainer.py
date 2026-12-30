"""Unified outer step-orchestration state machine (`TrainerEngine`) parameterized by `StepEngine`.

Encapsulates the backend-agnostic training loop lifecycle shared between MLX and PyTorch:
  - Step iteration & cooperative stop / recall checks
  - `MetricBuffer` recording & strict flushing before evals/checkpoints/exit
  - Milestone judging (`judge_milestones`)
  - Checkpoint cadence, retention (`retain`), and optional async cloud upload queueing
  - Clean status termination (`finished`, `stopped`, `recalled`)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from nothingup.kernel import train_common

if TYPE_CHECKING:
    from nothingup.kernel.voyage_state import VoyageContext


@dataclass
class TrainerRuntime:
    """Bundled orchestration hooks and cadence settings for `TrainerEngine`."""

    metrics_sink: Any = None
    metrics_every: int = train_common.METRICS_EVERY
    ckpt_every: int = 0
    eval_every: int = 0
    should_stop: Callable[[], bool] | None = None
    is_recalled: Callable[[], bool] | None = None
    on_checkpoint: Callable[[Path, int], None] | None = None
    on_milestone: Callable[[int, dict[str, float]], bool] | None = None
    loader: Any = None
    rec: Any = None
    log: Callable[[str], None] | None = None
    stop_watcher: Any = None
    stop_after: int | None = None
    plateau_step: int | None = None
    boundary_steps: frozenset[int] | set[int] = frozenset()
    milestones: Any = None
    judged_milestones: set | None = None
    is_main: bool = True
    sync_stop_recall: Callable[[bool, str | None], tuple[bool, str | None]] | None = None
    barrier_fn: Callable[[], None] | None = None
    ckpt_uploader: Any = None
    retain_fn: Callable[[], None] | None = None
    sync_scalar: Callable[[float], float] | None = None
    alert_fn: Callable[[str, str], None] | None = None


@dataclass
class StepResult:
    """Per-step scalars and token accounting returned by a `StepEngine`."""

    loss: float
    tokens: int
    lr: float
    grad_norm: float | None = None
    extras: dict[str, float] = field(default_factory=dict)


@runtime_checkable
class StepEngine(Protocol):
    """Backend-specific inner step engine (`MLXStepEngine` or `TorchStepEngine`)."""

    def step(self, step_idx: int) -> StepResult: ...
    def save_checkpoint(self, step_idx: int, tokens_seen: int, wall_seconds: float) -> Path | None: ...
    def run_eval(self, step_idx: int) -> dict[str, float]: ...


@dataclass
class TrainerOutcome:
    status: str  # "finished" | "stopped" | "recalled"
    step: int
    tokens_seen: int
    wall_seconds: float
    last_loss: float | None = None
    checkpoints: list[Path] = field(default_factory=list)


CHECKPOINT_LATE_S = 20 * 60.0  # no save for this long is said out loud


class TrainerEngine:
    """Backend-agnostic outer training loop driver (`MLXStepEngine` & `TorchStepEngine`)."""

    def __init__(
        self,
        *,
        run_id: str,
        spec: dict[str, Any],
        engine: StepEngine,
        total_steps: int,
        start_step: int = 0,
        tokens_seen: int = 0,
        wall_before: float = 0.0,
        runtime: TrainerRuntime | None = None,
        metrics_sink: Any = None,
        metrics_every: int = train_common.METRICS_EVERY,
        ckpt_every: int = 0,
        eval_every: int = 0,
        should_stop: Callable[[], bool] | None = None,
        is_recalled: Callable[[], bool] | None = None,
        on_checkpoint: Callable[[Path, int], None] | None = None,
        on_milestone: Callable[[int, dict[str, float]], bool] | None = None,
        # Production voyage orchestration hooks (used by MLXStepEngine & TorchStepEngine)
        loader: Any = None,
        rec: Any = None,
        log: Callable[[str], None] | None = None,
        stop_watcher: Any = None,
        stop_after: int | None = None,
        plateau_step: int | None = None,
        boundary_steps: frozenset[int] | set[int] = frozenset(),
        milestones: Any = None,
        judged_milestones: set | None = None,
        is_main: bool = True,
        sync_stop_recall: Callable[[bool, str | None], tuple[bool, str | None]] | None = None,
        barrier_fn: Callable[[], None] | None = None,
        ckpt_uploader: Any = None,
        retain_fn: Callable[[], None] | None = None,
        sync_scalar: Callable[[float], float] | None = None,
        alert_fn: Callable[[str, str], None] | None = None,
    ):
        rt = runtime or TrainerRuntime(
            metrics_sink=metrics_sink,
            metrics_every=metrics_every,
            ckpt_every=ckpt_every,
            eval_every=eval_every,
            should_stop=should_stop,
            is_recalled=is_recalled,
            on_checkpoint=on_checkpoint,
            on_milestone=on_milestone,
            loader=loader,
            rec=rec,
            log=log,
            stop_watcher=stop_watcher,
            stop_after=stop_after,
            plateau_step=plateau_step,
            boundary_steps=boundary_steps,
            milestones=milestones,
            judged_milestones=judged_milestones,
            is_main=is_main,
            sync_stop_recall=sync_stop_recall,
            barrier_fn=barrier_fn,
            ckpt_uploader=ckpt_uploader,
            retain_fn=retain_fn,
            sync_scalar=sync_scalar,
            alert_fn=alert_fn,
        )
        self.run_id = run_id
        self.spec = spec
        self.engine = engine
        self.total_steps = total_steps
        self.start_step = start_step
        self.tokens_seen = tokens_seen
        self.wall_before = wall_before
        self.metrics_sink = rt.metrics_sink
        self.metrics_every = max(1, int(rt.metrics_every))
        self.ckpt_every = max(0, int(rt.ckpt_every))
        self.eval_every = max(0, int(rt.eval_every))
        self.should_stop = rt.should_stop or (lambda: False)
        self.is_recalled = rt.is_recalled or (lambda: False)
        self.on_checkpoint = rt.on_checkpoint
        self.on_milestone = rt.on_milestone
        self.loader = rt.loader
        self.rec = rt.rec
        self.log = rt.log or (lambda _s: None)
        self.stop_watcher = rt.stop_watcher
        self.stop_after = rt.stop_after
        self.plateau_step = rt.plateau_step
        self.boundary_steps = frozenset(rt.boundary_steps)
        self.milestones = rt.milestones
        self.judged_milestones = rt.judged_milestones if rt.judged_milestones is not None else set()
        self.is_main = bool(rt.is_main)
        self.sync_stop_recall = rt.sync_stop_recall
        self.barrier_fn = rt.barrier_fn
        self.ckpt_uploader = rt.ckpt_uploader
        self.retain_fn = rt.retain_fn
        self.sync_scalar = rt.sync_scalar  # the main card's number on every card (a collective)
        self.alert_fn = rt.alert_fn
        self.ckpt_minutes = train_common.checkpoint_minutes(spec)
        self._pace_mark: tuple[float, int] | None = None

    @classmethod
    def from_context(
        cls,
        ctx: VoyageContext,
        engine: StepEngine,
        *,
        runtime: TrainerRuntime,
        wall_before: float = 0.0,
    ) -> TrainerEngine:
        """Construct a `TrainerEngine` directly from a `VoyageContext` and `TrainerRuntime`."""
        return cls(
            run_id=ctx.spec.run_id,
            spec=ctx.spec.spec,
            engine=engine,
            total_steps=ctx.spec.total_steps,
            start_step=ctx.spec.start_step,
            tokens_seen=ctx.cursor.tokens_seen,
            wall_before=wall_before,
            runtime=runtime,
        )

    def _alert(self, kind: str, message: str) -> None:
        if self.alert_fn is not None:
            self.alert_fn(kind, message)
        else:
            train_common.alert(self.log, kind, message)

    def _time_to_save(self, since: float) -> bool:
        """Whether `every_minutes` have passed since the last save: the main card's clock, told to every card, so
        no card walks into a save (a collective) that the others have not."""
        if not self.ckpt_minutes:
            return False
        due = float(time.time() - since >= self.ckpt_minutes * 60.0)
        if self.sync_scalar is not None:
            due = self.sync_scalar(due)
        return bool(due)

    def _check_first_checkpoint(self, path: Path) -> None:
        """A hire's first checkpoint is read back before it is recorded, uploaded or allowed to prune older ones."""
        verify = getattr(self.engine, "verify_checkpoint", None)
        if verify is None:
            return
        problems = verify(path)
        if not problems:
            return
        from nothingup.kernel import checkpoint_guard

        why = f"run {self.run_id[:12]}: the first checkpoint is wrong: " + "; ".join(problems)
        checkpoint_guard.reject(path)
        self._alert("refused", why)
        raise checkpoint_guard.BadCheckpoint(why)

    def _score_unread(self, step: int) -> None:
        score = getattr(self.engine, "score_checkpoint", None)
        if score is None:
            return
        try:
            score(step)
        except Exception as e:  # noqa: BLE001 - a reading must not stop the training itself
            self._alert("progress_eval_failed", f"run {self.run_id[:12]}: unread set not scored at step {step}: {e}")

    def _retune_checkpoint_every(self, step: int, now: float) -> None:
        """At every `CKPT_RETUNE_STEPS`th step (all cards reach it together): measure the seconds a step took since the last
        mark, fit `every_minutes` to it, and give every card the main card's answer."""
        if self._pace_mark is None:
            self._pace_mark = (now, step)
            return
        t0, s0 = self._pace_mark
        self._pace_mark = (now, step)
        step_s = (now - t0) / (step - s0) if step > s0 else None
        configured = int(self.spec["checkpoint"]["every_steps"])
        eff = train_common.steps_for_minutes(float(self.ckpt_minutes or 0), step_s, configured) if self.is_main else None
        said = self.sync_scalar(float(eff or 0)) if self.sync_scalar is not None else float(eff or 0)
        eff = int(said) or None
        if eff != train_common._EFFECTIVE_CKPT_EVERY["steps"]:
            self.log(f"checkpoints: every {eff or configured} steps now (every_minutes {self.ckpt_minutes:g}, "
                     f"{step_s:.2f} s a step)" if step_s else f"checkpoints: every {eff or configured} steps now")  # fmt: skip
        train_common.set_effective_checkpoint_every(eff)

    def _flush_metrics(self, strict: bool = False) -> None:
        if self.is_main and self.metrics_sink is not None and hasattr(self.metrics_sink, "flush"):
            self.metrics_sink.flush(strict=strict)

    def _record(self, step: int, values: dict[str, float]) -> None:
        if not self.is_main or self.metrics_sink is None:
            return
        if hasattr(self.metrics_sink, "add"):
            self.metrics_sink.add(self.run_id, step, values)
        elif hasattr(self.metrics_sink, "metrics"):
            self.metrics_sink.metrics(self.run_id, step, values)

    def run_voyage(self) -> dict[str, Any]:
        """Drive a full production MLX or PyTorch voyage over `self.loader`, handling evals, milestones,
        WSD plateau checkpoints, retention, async cloud upload, graceful stop, recall, and clean exit."""
        t_run = time.time()
        step = self.start_step
        tokens_seen = self.tokens_seen
        total = self.total_steps
        rid = self.run_id
        last_save_at = time.time()
        last_overdue_alert = 0.0
        first_checkpoint_checked = False
        for item in self.loader:
            res = self.engine.step_item(item)  # type: ignore[attr-defined]
            step = int(res.extras.get("step", step + 1))
            tokens_seen = int(res.extras.get("tokens_seen", tokens_seen + int(res.tokens)))
            # before the deferred-sync skip: with `sync_every` > 1 most steps are skipped below, and a retune left after the skip
            # ran only where a sync step fell on a multiple of 100 (every 400th with the default 16). Every card reaches this
            # line at the same step, so the broadcast inside it is safe
            if self.ckpt_minutes and step % train_common.CKPT_RETUNE_STEPS == 0:
                self._retune_checkpoint_every(step, time.time())
            if res.extras.get("deferred_sync"):
                continue
            latest = self.engine.run_eval(step)
            recall_reason = (
                train_common.judge_milestones(
                    self.milestones, step, latest, self.judged_milestones, rid, self.rec, self.log
                )
                if self.is_main
                else None
            )
            stopping = bool(self.stop_watcher is not None and self.stop_watcher.signal is not None and step < total)
            if self.sync_stop_recall is not None:
                stopping, recall_reason = self.sync_stop_recall(stopping, recall_reason)
                stopping = bool(stopping) and step < total
            is_plateau = self.plateau_step is not None and step == self.plateau_step
            is_boundary = step in self.boundary_steps
            ckpt_path: Path | None = None
            time_due = self._time_to_save(last_save_at)
            if train_common.checkpoint_due(self.spec, step, total) or time_due or is_plateau or is_boundary or recall_reason or stopping:
                wall = self.wall_before + time.time() - t_run
                if self.is_main:
                    self._flush_metrics(strict=True)
                ckpt_kw: dict[str, Any] = {"is_plateau": is_plateau}
                if is_boundary:
                    ckpt_kw["is_phase_boundary"] = True
                ckpt_path = self.engine.save_checkpoint(step, tokens_seen, wall, **ckpt_kw)  # type: ignore[call-arg]
                if self.is_main and ckpt_path is not None:
                    if not first_checkpoint_checked:
                        first_checkpoint_checked = True
                        self._check_first_checkpoint(ckpt_path)
                    art_kind = (
                        "phase_boundary_checkpoint"
                        if is_boundary
                        else ("plateau_checkpoint" if is_plateau else "checkpoint")
                    )
                    self.rec.artifact(rid, step, art_kind, str(ckpt_path), "", "")
                    if self.ckpt_uploader is not None and not getattr(self.engine, "handles_async_upload", False):
                        self.ckpt_uploader.enqueue(ckpt_path)
                    if self.retain_fn is not None:
                        self.retain_fn()
                    self._score_unread(step)
                # every card takes the save as made, so the next timed one is counted from here
                last_save_at = time.time() if (not self.is_main or ckpt_path is not None) else last_save_at
                if self.barrier_fn is not None:
                    self.barrier_fn()
            now = time.time()
            if self.is_main and now - last_save_at >= CHECKPOINT_LATE_S and now - last_overdue_alert >= CHECKPOINT_LATE_S:
                self._alert(
                    "checkpoint_overdue",
                    f"run {rid[:12]}: no checkpoint saved for {(now - last_save_at) / 60:.1f} minutes at step {step} "
                    f"(the limit is {CHECKPOINT_LATE_S / 60:.0f})",
                )
                last_overdue_alert = now
            if stopping and not recall_reason:
                if self.ckpt_uploader is not None:
                    self.ckpt_uploader.flush()
                sig = self.stop_watcher.signal if self.stop_watcher is not None else None
                return train_common.end_stopped(
                    rid,
                    self.rec,
                    self.log,
                    step=step,
                    signal=sig,
                    tokens_seen=tokens_seen,
                    wall=self.wall_before + time.time() - t_run,
                    checkpoint=ckpt_path.name if (self.is_main and ckpt_path is not None) else "",
                    main=self.is_main,
                )
            if recall_reason:
                if self.ckpt_uploader is not None:
                    self.ckpt_uploader.flush()
                return train_common.end_recalled(
                    rid,
                    self.rec,
                    self.log,
                    step=step,
                    reason=recall_reason,
                    tokens_seen=tokens_seen,
                    wall=self.wall_before + time.time() - t_run,
                    main=self.is_main,
                )
            if self.stop_after is not None and step >= self.stop_after:
                if self.ckpt_uploader is not None:
                    self.ckpt_uploader.flush()
                if self.is_main:
                    self._flush_metrics(strict=True)
                    self.log(f"stopping at step {step} (stop_after)")
                return {"run_id": rid, "step": step, "status": "running"}
            if step >= total:
                # the voyage ends at its own total, not at the stream's end: a phase's `until_tokens` can name a
                # shorter voyage than the diet, and the loop must stop there (1 December: the hull screen's 2.5B
                # cap trained past 38,147 steps because only the stream's 173,700 ended it)
                break

        if self.ckpt_uploader is not None and not self.ckpt_uploader.flush():
            self.log("final checkpoint is NOT committed to the bucket: the charter must bring it home by rsync")
        if self.is_main:
            self._flush_metrics(strict=True)
        return train_common.end_finished(
            rid,
            self.rec,
            self.log,
            step=step,
            tokens_seen=tokens_seen,
            wall=self.wall_before + time.time() - t_run,
            main=self.is_main,
        )

    def run(self) -> TrainerOutcome | dict[str, Any]:
        if self.loader is not None:
            return self.run_voyage()
        t0 = time.monotonic()
        step = self.start_step
        tokens = self.tokens_seen
        last_loss: float | None = None
        ckpts: list[Path] = []
        status = "finished"

        for step in range(self.start_step + 1, self.total_steps + 1):
            res = self.engine.step(step)
            tokens += int(res.tokens)
            last_loss = float(res.loss)
            wall = self.wall_before + (time.monotonic() - t0)

            if step % self.metrics_every == 0 or step == self.total_steps or step == self.start_step + 1:
                payload: dict[str, float] = {
                    "loss": last_loss,
                    "lr": float(res.lr),
                    "tokens_seen": float(tokens),
                    **{k: float(v) for k, v in res.extras.items()},
                }
                if res.grad_norm is not None:
                    payload["grad_norm"] = float(res.grad_norm)
                self._record(step, payload)

            if self.eval_every and (step % self.eval_every == 0 or step == self.total_steps):
                self._flush_metrics(strict=False)
                ev = self.engine.run_eval(step) or {}
                if ev:
                    self._record(step, ev)
                if self.on_milestone is not None and not self.on_milestone(step, ev):
                    status = "stopped"
                    break

            if self.ckpt_every and (step % self.ckpt_every == 0 or step == self.total_steps):
                self._flush_metrics(strict=True)
                p = self.engine.save_checkpoint(step, tokens, wall)
                if p is not None:
                    ckpts.append(p)
                    if self.on_checkpoint is not None:
                        self.on_checkpoint(p, step)

            if self.is_recalled():
                status = "recalled"
                break
            if self.should_stop():
                status = "stopped"
                break

        wall_total = self.wall_before + (time.monotonic() - t0)
        self._flush_metrics(strict=True)
        return TrainerOutcome(
            status=status,
            step=step,
            tokens_seen=tokens,
            wall_seconds=wall_total,
            last_loss=last_loss,
            checkpoints=ckpts,
        )
