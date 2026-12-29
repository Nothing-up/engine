"""Cohesive checkpoint, EMA flush, verification & async-save helpers extracted from `train_torch.py`."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from nothingup.kernel import train_common as T
from nothingup.kernel.step_torch import save_checkpoint, save_checkpoint_flat, state_np

if TYPE_CHECKING:
    from nothingup.kernel.voyage_state import VoyageContext


def verify_torch_checkpoint(ctx: VoyageContext, path: Any) -> list[str]:
    """Flush any pending async write and run `checkpoint_guard.checkpoint_problems`."""
    res = ctx.resources
    sp = ctx.spec
    if res.async_ckpt_writer is not None:
        res.async_ckpt_writer.flush()
    from nothingup.kernel import checkpoint_guard

    problems = checkpoint_guard.checkpoint_problems(path, sp.spec)
    if problems and sp.legacy_resume:
        if res.log is not None:
            res.log("WARNING: existing run, checkpoint kept as it always was: " + "; ".join(problems))
        return []
    return problems


def save_torch_checkpoint(
    ctx: VoyageContext,
    step_idx: int,
    toks: int,
    wall: float,
    *,
    is_plateau: bool = False,
    is_phase_boundary: bool = False,
) -> tuple[Any, dict[str, Any] | None]:
    """Save a PyTorch training checkpoint (ZeRO-1, async writer, or sync) and enqueue deferred scoring."""
    sp = ctx.spec
    res = ctx.resources
    cur = ctx.cursor
    rid = sp.run_id
    total = sp.total_steps
    ema_weights = cur.ema_weights

    z1_master_np = None
    z1_opt_np = None
    z1_ema_np = None
    if res.zero1_opt is not None:
        z1_master_np, z1_opt_np = res.zero1_opt.gather_flat_np()
        if ema_weights is not None:
            z1_ema_np = res.zero1_opt.gather_dict_np(ema_weights)
    if not ctx.is_main:
        return None, ema_weights

    meta = T.checkpoint_metadata(
        run_id=rid,
        step=step_idx,
        tokens_seen=toks,
        wall_seconds=wall,
        tokeniser_id=sp.tokeniser_id,
        total_steps=total,
        backend="torch",
        extra={
            **({"plateau": True} if is_plateau else {}),
            **({"phase_boundary": True} if is_phase_boundary else {}),
            **({"align_adapt": res.adapt.state()} if res.adapt is not None and res.adapt.method != "fixed" else {}),
            **({"ema_updates": cur.ema_updates, "ema_decay": sp.ema_decay} if ema_weights is not None else {}),
        },
    )

    def _enqueue_scorer(saved_p: Any, _rid: str = rid, _step: int = step_idx) -> None:
        if saved_p is not None and res.async_scorer is not None and sp.deferred_gen_evals:
            res.async_scorer.enqueue(
                _rid,
                _step,
                saved_p,
                sp.deferred_gen_evals,
                dispatch=os.environ.get("NOTHINGUP_ASYNC_SCORE_DISPATCH", "0") == "1",
            )

    if res.zero1_opt is not None:
        assert z1_master_np is not None and z1_opt_np is not None
        saved = save_checkpoint_flat(
            rid, step_idx, {**z1_master_np, **state_np(res.raw_model)}, z1_opt_np, meta, ema_np=z1_ema_np
        )
    elif res.async_ckpt_writer is not None:
        weights = {**res.master, **res.raw_model.state_tensors()} if sp.has_state else res.master
        opt_flat = dict(res.opt.state_flat())
        if res.muon is not None:
            opt_flat.update(res.muon.state_flat())
        bundle = {"master": weights, "ema": ema_weights, "opt": opt_flat}

        def _write_snapshot(snap: dict[str, Any], _rid: str = rid, _step: int = step_idx, _meta: dict[str, Any] = meta):
            m_np = {k: v.numpy() for k, v in snap["master"].items()}
            e_np = (
                {k: v.numpy() for k, v in snap["ema"].items()}
                if snap.get("ema") is not None
                else None
            )
            return save_checkpoint_flat(_rid, _step, m_np, snap["opt"], _meta, ema_np=e_np)

        def _on_written(saved_p: Any, _rid: str = rid, _step: int = step_idx) -> None:
            _enqueue_scorer(saved_p, _rid, _step)
            if saved_p is not None and res.ckpt_uploader is not None:
                res.ckpt_uploader.enqueue(saved_p)

        expected_path = T.checkpoint_root(rid) / f"step-{step_idx}"
        res.async_ckpt_writer.submit(_write_snapshot, bundle, on_complete=_on_written)
        if step_idx == total or is_plateau or is_phase_boundary:
            return res.async_ckpt_writer.flush(), ema_weights
        return expected_path, ema_weights
    else:
        weights = {**res.master, **res.raw_model.state_tensors()} if sp.has_state else res.master
        saved = save_checkpoint(rid, step_idx, weights, res.opt, meta, res.muon, ema=ema_weights)

    _enqueue_scorer(saved)
    return saved, ema_weights
