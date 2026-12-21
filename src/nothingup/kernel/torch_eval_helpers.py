"""Cohesive receipt building, voyage evaluation & unread-scoring helpers extracted from `train_torch.py`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nothingup.kernel import train_common as T

if TYPE_CHECKING:
    from nothingup.kernel.voyage_state import VoyageContext


def write_training_receipt(ctx: VoyageContext, at: int) -> str | None:
    """Build, verify, and record the trainer's live receipt on the main rank."""
    if not ctx.is_main:
        return None
    from nothingup.kernel import receipt as receipt_mod

    sp = ctx.spec
    res = ctx.resources
    cur = ctx.cursor
    try:
        live_receipt = receipt_mod.build_receipt(
            sp.spec,
            model=res.raw_model,
            master=res.master,
            opt=res.opt,
            muon=res.muon,
            muon_keys=res.muon_keys,
            stream=res.stream,
            prep=res.prep,
            lr_fn=res.lr_fn,
            total_steps=sp.total_steps,
            start_step=at,
            mtp_weight=cur.mtp_weight,
            z_loss=sp.z_weight,
            parent_checkpoint=sp.inherit.get("_checkpoint") if isinstance(sp.inherit, dict) else None,
            parent_use_ema=sp.inherit.get("_use_ema") if isinstance(sp.inherit, dict) else None,
            resumed_from=sp.ckpt,
            phase_index=res.curriculum_ctrl.phase_for_step(at).index if res.curriculum_ctrl is not None else None,
            boundaries=sp.boundary_steps,
            zero1_opt=res.zero1_opt,
            stream_steps=sp.curriculum_inputs[0],
            tokens_per_step=sp.curriculum_inputs[1],
        )
        problems = receipt_mod.compare_receipt(live_receipt, sp.spec)
        if problems and sp.legacy_resume:
            live_receipt["legacy_mismatches"] = problems
            res.log(
                "WARNING: existing run resumes with a receipt mismatch, as it has always trained: "
                + "; ".join(problems)
            )
        elif problems:
            why = "trainer receipt does not match the launch spec: " + "; ".join(problems)
            T.alert(res.log, "refused", f"run {sp.run_id[:12]}: {why}")
            receipt_mod.record_receipt(res.rec, sp.run_id, at, live_receipt)
            raise receipt_mod.ReceiptMismatch(why)
        fingerprint = receipt_mod.record_receipt(res.rec, sp.run_id, at, live_receipt)
        res.log(f"receipt: {fingerprint[:16]} at step {at}")
        return str(fingerprint)
    except receipt_mod.ReceiptMismatch:
        raise
    except Exception as e:  # noqa: BLE001
        if not sp.legacy_resume:
            raise
        res.log(f"WARNING: no receipt for this existing run ({e.__class__.__name__}: {e})")
        return None


def run_torch_eval(ctx: VoyageContext, step_idx: int) -> Any:
    """Execute scheduled evaluation reading and optional alignment adaptation on the main rank."""
    sp = ctx.spec
    res = ctx.resources
    cur = ctx.cursor
    eval_due = (
        step_idx % sp.every_eval == 0
        or step_idx == sp.total_steps
        or bool(sp.light_every and step_idx % sp.light_every == 0)
    )
    eval_master = (
        res.zero1_opt.gather_master_cpu()
        if (
            res.zero1_opt is not None
            and eval_due
            and (sp.offline or sp.defer_all_evals)
            and not T.checkpoint_due(sp.spec, step_idx, sp.total_steps)
        )
        else res.master
    )
    latest = (
        T.read_voyage(
            sp.spec,
            sp.run_id,
            step_idx,
            sp.total_steps,
            res.raw_model,
            res.prep,
            res.rec,
            res.log,
            sp.offline,
            eval_master,
            res.buf,
            defer_all=sp.defer_all_evals,
        )
        if ctx.is_main
        else None
    )
    del eval_master
    res.raw_model.train()
    last_x, last_y = cur.last_xy
    if res.adapt is not None and latest is not None and last_x is not None:
        res.adapt.after_reading(step_idx, latest, res.raw_model, last_x, last_y)
        res.raw_model.train()
    return latest


def score_torch_unread(ctx: VoyageContext, step_idx: int) -> None:
    """Score the held-out fixed unread set on the main rank and restore train mode."""
    if not ctx.is_main:
        return
    sp = ctx.spec
    res = ctx.resources
    T.score_unread(sp.spec, sp.run_id, step_idx, res.raw_model, res.prep, res.rec, res.log)
    res.raw_model.train()
