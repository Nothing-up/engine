"""Cohesive receipt building, voyage evaluation & unread-scoring helpers extracted from `train_torch.py`."""

from __future__ import annotations

from typing import Any

from nothingup.kernel import train_common as T


def write_training_receipt(
    *,
    at: int,
    spec: dict[str, Any],
    rid: str,
    raw_model: Any,
    master: dict[str, Any],
    opt: Any,
    muon: Any,
    muon_keys: Any,
    stream: Any,
    prep: Any,
    lr_fn: Any,
    total: int,
    mtp_weight: float,
    z_weight: float,
    inherit: Any,
    ckpt: Any,
    curriculum_ctrl: Any,
    boundary_steps: Any,
    zero1_opt: Any,
    curriculum_inputs: tuple[Any, Any],
    rec: Any,
    log: Any,
    is_main: bool = True,
    legacy_resume: bool = False,
) -> str | None:
    """Build, verify, and record the trainer's live receipt on the main rank."""
    if not is_main:
        return None
    from nothingup.kernel import receipt as receipt_mod

    try:
        live_receipt = receipt_mod.build_receipt(
            spec,
            model=raw_model,
            master=master,
            opt=opt,
            muon=muon,
            muon_keys=muon_keys,
            stream=stream,
            prep=prep,
            lr_fn=lr_fn,
            total_steps=total,
            start_step=at,
            mtp_weight=mtp_weight,
            z_loss=z_weight,
            parent_checkpoint=inherit.get("_checkpoint") if isinstance(inherit, dict) else None,
            parent_use_ema=inherit.get("_use_ema") if isinstance(inherit, dict) else None,
            resumed_from=ckpt,
            phase_index=curriculum_ctrl.phase_for_step(at).index if curriculum_ctrl is not None else None,
            boundaries=boundary_steps,
            zero1_opt=zero1_opt,
            stream_steps=curriculum_inputs[0],
            tokens_per_step=curriculum_inputs[1],
        )
        problems = receipt_mod.compare_receipt(live_receipt, spec)
        if problems and legacy_resume:
            live_receipt["legacy_mismatches"] = problems
            log(
                "WARNING: existing run resumes with a receipt mismatch, as it has always trained: "
                + "; ".join(problems)
            )
        elif problems:
            why = "trainer receipt does not match the launch spec: " + "; ".join(problems)
            T.alert(log, "refused", f"run {rid[:12]}: {why}")
            receipt_mod.record_receipt(rec, rid, at, live_receipt)
            raise receipt_mod.ReceiptMismatch(why)
        fingerprint = receipt_mod.record_receipt(rec, rid, at, live_receipt)
        log(f"receipt: {fingerprint[:16]} at step {at}")
        return str(fingerprint)
    except receipt_mod.ReceiptMismatch:
        raise
    except Exception as e:  # noqa: BLE001
        if not legacy_resume:
            raise
        log(f"WARNING: no receipt for this existing run ({e.__class__.__name__}: {e})")
        return None


def run_torch_eval(
    *,
    step_idx: int,
    spec: dict[str, Any],
    rid: str,
    total: int,
    every_eval: int,
    light_every: int,
    raw_model: Any,
    prep: Any,
    rec: Any,
    log: Any,
    offline: bool,
    master: dict[str, Any],
    buf: Any,
    defer_all_evals: bool,
    is_main: bool,
    zero1_opt: Any = None,
    adapt: Any = None,
    last_xy: list[Any] | None = None,
) -> Any:
    """Execute scheduled evaluation reading and optional alignment adaptation on the main rank."""
    eval_due = step_idx % every_eval == 0 or step_idx == total or bool(light_every and step_idx % light_every == 0)
    eval_master = (
        zero1_opt.gather_master_cpu()
        if (zero1_opt is not None and eval_due and (offline or defer_all_evals) and not T.checkpoint_due(spec, step_idx, total))
        else master
    )
    latest = (
        T.read_voyage(spec, rid, step_idx, total, raw_model, prep, rec, log, offline, eval_master, buf, defer_all=defer_all_evals)
        if is_main
        else None
    )
    del eval_master
    raw_model.train()
    if adapt is not None and latest is not None and last_xy is not None and last_xy[0] is not None:
        adapt.after_reading(step_idx, latest, raw_model, last_xy[0], last_xy[1])
        raw_model.train()
    return latest


def score_torch_unread(
    *,
    step_idx: int,
    spec: dict[str, Any],
    rid: str,
    raw_model: Any,
    prep: Any,
    rec: Any,
    log: Any,
    is_main: bool,
) -> None:
    """Score the held-out fixed unread set on the main rank and restore train mode."""
    if not is_main:
        return
    T.score_unread(spec, rid, step_idx, raw_model, prep, rec, log)
    raw_model.train()
