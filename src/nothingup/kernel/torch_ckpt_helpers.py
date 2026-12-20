"""Cohesive checkpoint, EMA flush, verification & async-save helpers extracted from `train_torch.py`."""

from __future__ import annotations

import os
from typing import Any

from nothingup.kernel import train_common as T
from nothingup.kernel.step_torch import save_checkpoint, save_checkpoint_flat, state_np


def verify_torch_checkpoint(
    path: Any,
    spec: dict[str, Any],
    *,
    async_ckpt_writer: Any = None,
    legacy_resume: bool = False,
    log=None,
) -> list[str]:
    """Flush any pending async write and run `checkpoint_guard.checkpoint_problems`."""
    if async_ckpt_writer is not None:
        async_ckpt_writer.flush()
    from nothingup.kernel import checkpoint_guard

    problems = checkpoint_guard.checkpoint_problems(path, spec)
    if problems and legacy_resume:
        if log is not None:
            log("WARNING: existing run, checkpoint kept as it always was: " + "; ".join(problems))
        return []
    return problems


def save_torch_checkpoint(
    *,
    rid: str,
    step_idx: int,
    toks: int,
    wall: float,
    total: int,
    tokeniser_id: str,
    master: dict[str, Any],
    raw_model: Any,
    opt: Any,
    muon: Any = None,
    ema_weights: dict[str, Any] | None = None,
    ema_updates: int = 0,
    ema_decay: float | None = None,
    has_state: bool = False,
    is_main: bool = True,
    zero1_opt: Any = None,
    async_ckpt_writer: Any = None,
    async_scorer: Any = None,
    deferred_gen_evals: Any = None,
    ckpt_uploader: Any = None,
    adapt: Any = None,
    is_plateau: bool = False,
    is_phase_boundary: bool = False,
) -> tuple[Any, dict[str, Any] | None]:
    """Save a PyTorch training checkpoint (ZeRO-1, async writer, or sync) and enqueue deferred scoring."""
    z1_master_np = None
    z1_opt_np = None
    z1_ema_np = None
    if zero1_opt is not None:
        z1_master_np, z1_opt_np = zero1_opt.gather_flat_np()
        if ema_weights is not None:
            z1_ema_np = zero1_opt.gather_dict_np(ema_weights)
    if not is_main:
        return None, ema_weights

    meta = T.checkpoint_metadata(
        run_id=rid,
        step=step_idx,
        tokens_seen=toks,
        wall_seconds=wall,
        tokeniser_id=tokeniser_id,
        total_steps=total,
        backend="torch",
        extra={
            **({"plateau": True} if is_plateau else {}),
            **({"phase_boundary": True} if is_phase_boundary else {}),
            **({"align_adapt": adapt.state()} if adapt is not None and adapt.method != "fixed" else {}),
            **({"ema_updates": ema_updates, "ema_decay": ema_decay} if ema_weights is not None else {}),
        },
    )

    def _enqueue_scorer(saved_p: Any, _rid: str = rid, _step: int = step_idx) -> None:
        if saved_p is not None and async_scorer is not None and deferred_gen_evals:
            async_scorer.enqueue(
                _rid,
                _step,
                saved_p,
                deferred_gen_evals,
                dispatch=os.environ.get("NOTHINGUP_ASYNC_SCORE_DISPATCH", "0") == "1",
            )

    if zero1_opt is not None:
        assert z1_master_np is not None and z1_opt_np is not None
        saved = save_checkpoint_flat(
            rid, step_idx, {**z1_master_np, **state_np(raw_model)}, z1_opt_np, meta, ema_np=z1_ema_np
        )
    elif async_ckpt_writer is not None:
        weights = {**master, **raw_model.state_tensors()} if has_state else master
        opt_flat = dict(opt.state_flat())
        if muon is not None:
            opt_flat.update(muon.state_flat())
        bundle = {"master": weights, "ema": ema_weights, "opt": opt_flat}

        def _write_snapshot(snap: dict[str, Any], _rid: str = rid, _step: int = step_idx, _meta: dict[str, Any] = meta):
            m_np = {k: v.numpy() for k, v in snap["master"].items()}
            e_np = (
                {k: v.numpy() for k, v in snap["ema"].items()}
                if snap.get("ema") is not None
                else None
            )
            return save_checkpoint_flat(_rid, _step, m_np, snap["opt"], _meta, ema_np=e_np)

        expected_path = T.checkpoint_root(rid) / f"step-{step_idx}"
        async_ckpt_writer.submit(_write_snapshot, bundle, on_complete=_enqueue_scorer)
        if step_idx == total or is_plateau or is_phase_boundary or ckpt_uploader is not None:
            return async_ckpt_writer.flush(), ema_weights
        return expected_path, ema_weights
    else:
        weights = {**master, **raw_model.state_tensors()} if has_state else master
        saved = save_checkpoint(rid, step_idx, weights, opt, meta, muon, ema=ema_weights)

    _enqueue_scorer(saved)
    return saved, ema_weights
