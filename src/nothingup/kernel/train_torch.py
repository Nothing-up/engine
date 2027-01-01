"""The training loop of train.py on PyTorch, for NVIDIA GPUs (CUDA), with the CPU for the tests.

Chosen per voyage by `model.backend: torch` in the spec (part of the run id) or NOTHINGUP_BACKEND=torch in the
environment (not part of it): thorp/models/backend.py. train.train hands such a voyage here; everything
that is not arithmetic (the spec, preparation, the data stream, the ledger, the evaluators, the scaffold's
schedule and checks) is train.py's own, imported, so the two loops cannot drift apart on those.

What is the same as the MLX loop, by construction:
- the model (thorp/models/gpt_torch.py: the same architecture, parameter names and shapes);
- fp32 master weights, the model computing in the spec's precision (bf16 unless fp32), gradients taken
  through the compute weights and cast to fp32;
- the optimiser: MLX's AdamW exactly (decoupled decay applied first, no bias correction), and MLX's
  clip_grad_norm (scale by max_norm / (norm + 1e-6) when above);
- every loss term: cross-entropy, distillation from a teacher, the copy-weighted tack (induction,
  duplicate, conclusion), the metre scaffold with its phases and starts, each head's own schedule, a teacher's
  heads as targets and the probe phase, the comparator and bridge riddles;
- checkpoints: the same files (model.safetensors, optimizer.safetensors, state.json) with the same names
  (MLX's optimizer layout: "<param>.m", "<param>.v", "step", "learning_rate"), so a checkpoint written by
  either backend resumes or is scored by the other;
- the ledger rows: the same metric names every step and every METRICS_EVERY steps (the sieves).

What this loop has not been taught it refuses (refuse_unsupported, below): a spec is read against the keys the loop
honours before any work is done, so a key train.py learns and this file does not is an error here, never a voyage
that quietly trains something else.

What is not: the random initialisation (torch's generator, not MLX's, so a torch voyage starts from other
weights unless it is seeded from a checkpoint) and the floating-point order of the kernels.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from nothingup.kernel.distributed import Zero1ShardedOptimizer

from nothingup.kernel import align_adapt, paths, protocols
from nothingup.kernel import train_common as T
from nothingup.kernel.cuda_graphs import CudaGraphMicroStepRunner
from nothingup.kernel.spec import UnsupportedSpec
from nothingup.kernel.step_torch import (  # noqa: F401
    HONOURED,
    OPAQUE,
    UNSUPPORTED,
    AdamW,
    FlatGradBuffer,
    Muon,
    _flat_np,
    _maybe_pull_cloud_checkpoint,
    _maybe_pull_seed_cloud_checkpoint,
    _pull_newer_cloud_checkpoint,
    _strip_none,
    _tril,
    align_head_losses,
    align_loss_torch,
    backward_accumulated,
    backward_split,
    build_model,
    ce_chunked,
    clip_grad_norm,
    compute_dtype,
    copy_mask,
    copy_weighted,
    device,
    drain_grads,
    drain_pending_steps,
    fused_linear_ce_zloss,
    hardware,
    init_model,
    is_sync_step,
    load_flat,
    load_master,
    load_model,
    load_seed_optimizer,
    load_teacher,
    make_muon,
    metre_flags,
    metre_target,
    peak_memory_gb,
    refuse_unsupported,
    riddle_batch_torch,
    riddle_losses,
    save_checkpoint,
    save_checkpoint_flat,
    save_flat,
    scaffold_head_losses,
    scaffold_loss,
    seeded_master,
    set_state,
    set_weights,
    sieves_keep_cpu,
    split_state,
    start_qat,
    state_np,
    structured_decision_loss,
    teacher_targets,
    topk_batch_slice,
    transplant_heads,
)
from nothingup.kernel.torch_ckpt_helpers import save_torch_checkpoint, verify_torch_checkpoint  # noqa: F401
from nothingup.kernel.torch_eval_helpers import (  # noqa: F401
    run_torch_eval,
    score_torch_unread,
    write_training_receipt,
)
from nothingup.kernel.voyage_state import (
    AuxBatches,
    BackwardResult,
    OptimizerStepResult,
    ScheduleState,
    StepCursor,
    UnpackedBatch,
    VoyageContext,
    VoyageResources,
    VoyageSpec,
)

tokmod = protocols.hook_proxy("tokeniser_mod")
_ledger = protocols.hook_proxy("ledger_mod")


def Ledger(*a, **k):
    return _ledger.Ledger(*a, **k)


def reader(*a, **k):
    return _ledger.reader(*a, **k)


def recorder(*a, **k):
    return _ledger.recorder(*a, **k)


def _sq(t: torch.Tensor) -> float:
    return float((t * t).sum())


def _has_varlen_ssm_mixers(model_spec: dict[str, Any]) -> bool:
    """Whether `model_spec` uses SSM/linear-attention mixers (`mamba`, `deltanet`, `kda`, `gdn2`, `log_linear`).

    Under `doc_mask=True`, `fla` varlen chunk kernels compute data-dependent chunk indices and Triton
    launch grids from `cu_seqlens` and reject zero-length padded segments, so static CUDA Graph capture
    must be disabled on these hulls.
    """
    from nothingup.kernel.models import components as _comp

    return bool(
        _comp.uses_mamba(model_spec)
        or _comp.uses_deltanet(model_spec)
        or _comp.uses_gdn2(model_spec)
        or _comp.uses_log_linear(model_spec)
    )


def _cuda_graphs_eligible(
    *,
    cuda_graphs_mode: str,
    dev_type: str,
    use_fused_head: bool,
    zero1_active: bool,
    overlap_active: bool,
    has_aux_teacher_or_picks: bool,
    split_adapt: bool,
    has_grad_buffer: bool,
    has_doc_mask: bool,
    model_spec: dict[str, Any],
) -> tuple[bool, str | None]:
    """Return `(eligible, skip_reason)` for `CudaGraphMicroStepRunner`."""
    if cuda_graphs_mode not in ("step", "auto") or dev_type != "cuda":
        return False, None
    if has_doc_mask and _has_varlen_ssm_mixers(model_spec):
        return (
            False,
            "fla varlen cu_seqlens kernels have data-dependent chunk grids incompatible with static CUDA graph capture",
        )
    ok = (
        use_fused_head
        and not zero1_active
        and not overlap_active
        and not has_aux_teacher_or_picks
        and not split_adapt
        and has_grad_buffer
    )
    return ok, (None if ok else "incompatible run configuration")


def _resolve_grad_overlap_on(
    *,
    is_distributed: bool,
    use_zero1: bool,
    grad_overlap: str,
    env_overlap_wanted: bool,
) -> bool:
    """Resolve whether bucketed DDP GradOverlap should be enabled."""
    if not is_distributed or use_zero1:
        return False
    if grad_overlap == "on":
        return True
    if grad_overlap == "off":
        return False
    return bool(env_overlap_wanted)


def is_mhc_routing_param(name: str) -> bool:
    """Return True for DeepSeek mHC Sinkhorn routing parameter keys."""
    return (
        ".mhc1." in name
        or ".mhc2." in name
        or ".mhc." in name
        or ".mhc_" in name
        or name.startswith("mhc")
    )


def apply_lr_scale_overrides(
    master: dict[str, torch.Tensor],
    mup_scales: dict[str, float],
    o: dict[str, Any],
    *,
    log=None,
) -> dict[str, float]:
    """Apply `deltanet_decay_lr_scale` and `mhc_routing_lr_scale` multipliers to `mup_scales` in place."""
    raw_dn_scale = o.get("deltanet_decay_lr_scale", 1.0)
    deltanet_decay_lr_scale = float(raw_dn_scale) if raw_dn_scale is not None else 1.0
    if deltanet_decay_lr_scale != 1.0:
        dn_keys = [k for k in master if k.endswith((".A_log", ".dt_bias"))]
        for k in dn_keys:
            mup_scales[k] = float(mup_scales.get(k, 1.0)) * deltanet_decay_lr_scale
        if dn_keys and log is not None:
            log(
                f"DeltaNet decay LR protection: scaling {len(dn_keys)} .A_log/.dt_bias param(s) by "
                f"{deltanet_decay_lr_scale:g}"
            )
    raw_mhc_scale = o.get("mhc_routing_lr_scale", 1.0)
    mhc_routing_lr_scale = float(raw_mhc_scale) if raw_mhc_scale is not None else 1.0
    if mhc_routing_lr_scale != 1.0:
        mhc_keys = [k for k in master if is_mhc_routing_param(k)]
        for k in mhc_keys:
            mup_scales[k] = float(mup_scales.get(k, 1.0)) * mhc_routing_lr_scale
        if mhc_keys and log is not None:
            log(
                f"mHC routing LR protection: scaling {len(mhc_keys)} mHC routing param(s) by "
                f"{mhc_routing_lr_scale:g}"
            )
    return mup_scales


def mask_consecutive_eos_targets(
    x: torch.Tensor, y: torch.Tensor, eos_id: int | None
) -> torch.Tensor:
    """Mask strictly consecutive pad-EOS transitions `(x == eos_id) & (y == eos_id)` to `-100`.

    Real end-of-document predictions (`x != eos_id` and `y == eos_id`) remain fully supervised.
    """
    if eos_id is None:
        return y
    eid = int(eos_id)
    pad_eos = (x == eid) & (y == eid)
    return torch.where(pad_eos, torch.full_like(y, -100), y)


def unpack_batch(vctx: VoyageContext, loader_item: Any) -> UnpackedBatch:
    """Unpack a loader item into `(batch, x, y, doc_meta, valid_count)` with optional dynamic masking and sharding."""
    sp = vctx.spec
    res = vctx.resources
    cur = vctx.cursor
    dev = res.dev
    dist_ctx = res.dist_ctx
    doc_meta = None
    valid_count: float | None = None
    tk_batch = None
    if res.dtk_reader is not None and isinstance(loader_item, tuple):
        base_len = (
            (5 if (sp.bg_doc_eos is not None and dev.type == "cuda") else 4)
            if res.bg_loss_mask_fn is not None
            else (3 if (sp.bg_doc_eos is not None and dev.type == "cuda") else 2)
        )
        if len(loader_item) == base_len + 1:
            tk_batch = loader_item[-1]
            loader_item = loader_item[:-1]
    if res.bg_loss_mask_fn is not None:
        if sp.bg_doc_eos is not None and dev.type == "cuda":
            batch, x_pre, y_pre, valid_count, doc_meta = loader_item
        else:
            batch, x_pre, y_pre, valid_count = loader_item
        tokens = None
    else:
        if sp.bg_doc_eos is not None and dev.type == "cuda":
            batch, tokens, doc_meta = loader_item
        else:
            batch, tokens = loader_item
        x_pre, y_pre = None, None
    if x_pre is not None and y_pre is not None:
        x, y = x_pre, y_pre
    else:
        assert tokens is not None
        x, y = tokens[:, :-1], tokens[:, 1:]
        if cur.active_phase_loss_mask == "assistant" and res.phase_span_ids is not None:
            x_np_m = x.detach().cpu().numpy()
            y_np_m = y.detach().cpu().numpy()
            m_np_dyn = res.packing_mod.assistant_loss_mask_vec(x_np_m, y_np_m, res.phase_span_ids)
            m_t_dyn = torch.as_tensor(m_np_dyn > 0, dtype=torch.bool, device=dev)
            y = torch.where(m_t_dyn, y, torch.full_like(y, -100))
    if sp.doc_eos_id is not None:
        y = mask_consecutive_eos_targets(x, y, sp.doc_eos_id)
    needs_shard = bool(dist_ctx is not None and dist_ctx.is_distributed and not sp.pre_sharded)
    if needs_shard:
        x, y = res.distributed_mod.shard_batch(x, y, dist_ctx)
        if (
            res.bg_loss_mask_fn is not None
            or (cur.active_phase_loss_mask == "assistant" and res.phase_span_ids is not None)
            or sp.doc_eos_id is not None
        ):
            valid_count = float((y != -100).sum().item())
    elif sp.doc_eos_id is not None and valid_count is not None:
        valid_count = float((y != -100).sum().item())
    return UnpackedBatch(batch=batch, x=x, y=y, doc_meta=doc_meta, valid_count=valid_count, tk_batch=tk_batch)


def advance_schedules(
    vctx: VoyageContext,
    step: int,
    *,
    apply_phase_setup_fn: Any = None,
    switch_qat_fn: Any = None,
    write_receipt_fn: Any = None,
) -> ScheduleState:
    """Advance curriculum/stretch/QAT state, update optimizer LRs, and compute scaffold weights for `step`."""
    sp = vctx.spec
    res = vctx.resources
    cur = vctx.cursor
    if res.curriculum_ctrl is not None:
        if apply_phase_setup_fn is not None:
            apply_phase_setup_fn(step)
        lr = res.lr_fn(step)
    else:
        if sp.stretch_cfg and not cur.stretch_applied and step >= sp.stretch_cfg["at_step"]:
            res.raw_model.set_stretch(
                rope_base=sp.stretch_cfg["rope_base"], yarn_factor=sp.stretch_cfg["yarn_factor"]
            )
            cur.stretch_applied = True
            if res.cuda_graph_runner is not None:
                res.cuda_graph_runner.reset()
            res.log(
                f"context stretch at step {step}: rope_base={sp.stretch_cfg['rope_base']} "
                f"yarn_factor={sp.stretch_cfg['yarn_factor']}"
            )
        if sp.qat_cfg and not cur.qat_enabled and step >= sp.qat_start_step:
            if switch_qat_fn is not None:
                switch_qat_fn(sp.qat_cfg, step)
            if write_receipt_fn is not None:
                write_receipt_fn(step)
        lr = res.lr_fn(step)
    res.opt.learning_rate = lr
    if res.muon is not None:
        res.muon.learning_rate = lr * (float(sp.o_cfg["muon"]["lr"]) / float(sp.o_cfg["lr"]))
    sc = sp.sc
    sw = T.scaffold_weight(step, sp.total_steps, sc) if sc else 0.0
    hw_list = T.scaffold_weights(step, sp.total_steps, sc) if sc else []
    empty_f32 = res.empty_f32 if res.empty_f32 is not None else torch.empty(0, dtype=torch.float32, device=res.dev)
    one_f32 = res.one_f32 if res.one_f32 is not None else torch.ones(1, dtype=torch.float32, device=res.dev)
    hw = torch.as_tensor(hw_list, dtype=torch.float32, device=res.dev) if sc else empty_f32
    on = (
        torch.as_tensor(T.scaffold_on(step, sp.total_steps, sc), dtype=torch.float32, device=res.dev)
        if sp.staged and sc is not None
        else one_f32
    )
    idle = T.pull_idle(step, sp.total_steps, sc, probing=sp.probing, aligned=res.aligner is not None)
    return ScheduleState(lr=lr, sw=sw, hw_list=hw_list, hw=hw, on=on, idle=idle)


def prepare_auxiliary_batches(
    vctx: VoyageContext,
    unpacked: UnpackedBatch,
    step: int,
    *,
    riddle_batch_fn: Any = None,
) -> AuxBatches:
    """Assemble optional riddle, alignment, and top-K distillation batches and run meta-adaptation if due."""
    sp = vctx.spec
    res = vctx.resources
    dev = res.dev
    dist_ctx = res.dist_ctx
    x, y = unpacked.x, unpacked.y
    rb = riddle_batch_fn(step) if (sp.riddle_cfg and riddle_batch_fn is not None) else {}
    aw_now = 0.0
    hw_align: list[float] = []
    if res.aligner is not None and res.adapt is not None:
        hw_align = res.adapt.head_weights(step)
        aw_now = sum(hw_align) / len(hw_align)
        if res.adapt.active(step):
            ta, ia, wa = res.aligner.maps.batch(res.aligner.rows(step), res.aligner.keys)
            rb = {
                **rb,
                "align": (
                    torch.as_tensor(np.asarray(ta), dtype=torch.long, device=dev),
                    torch.as_tensor(np.asarray(ia).astype(np.int64), device=dev),
                    torch.as_tensor(np.asarray(wa), dtype=torch.float32, device=dev),
                    torch.tensor(hw_align, dtype=torch.float32, device=dev),
                ),
                "align_env": res.adapt.envelope(step),
            }
    if unpacked.tk_batch is not None:
        tk_batch = unpacked.tk_batch
    elif res.dtk_reader is not None:
        tk_batch = topk_batch_slice(
            res.dtk_reader, unpacked.batch, x.shape[0], x.shape[1], step, dist_ctx, sp.pre_sharded, dev
        )
    else:
        tk_batch = None
    if (
        res.aligner is not None
        and res.adapt is not None
        and res.adapt.method == "meta"
        and rb.get("align") is not None
        and step % res.adapt.every == 0
    ):
        at_, ai_, aw_ = rb["align"][:3]
        _al = res.aligner
        res.adapt.meta_update(
            res.raw_model,
            res.params,
            (at_, ai_, aw_),
            lambda mdl, b: align_head_losses(mdl.forward_attending(b[0], _al.picks)[1], _al.slots, b[1], b[2]),
            x,
            y,
        )
    split = res.adapt is not None and res.adapt.method in align_adapt.SPLIT and rb.get("align") is not None
    is_dist = bool(dist_ctx is not None and dist_ctx.is_distributed)
    local_w = (
        float(unpacked.valid_count)
        if (
            (res.bg_loss_mask_fn is not None or vctx.cursor.active_phase_loss_mask == "assistant")
            and unpacked.valid_count is not None
            and is_dist
        )
        else None
    )
    use_zero1_overlap = (
        res.zero1_opt is not None
        and is_dist
        and res.distributed_mod.zero1_overlap_wanted()
        and not split
    )
    return AuxBatches(
        rb=rb,
        tk_batch=tk_batch,
        hw_align=hw_align,
        aw_now=aw_now,
        split=split,
        local_w=local_w,
        use_zero1_overlap=use_zero1_overlap,
    )


def forward_backward_microbatches(
    vctx: VoyageContext,
    unpacked: UnpackedBatch,
    sched: ScheduleState,
    aux: AuxBatches,
    step: int,
    *,
    loss_fn: Any,
) -> BackwardResult:
    """Run micro-batched forward/backward (with boundary OOM backoff), gradient reduction, clipping, and scalar packing."""
    sp = vctx.spec
    res = vctx.resources
    cur = vctx.cursor
    dev = res.dev
    dist_ctx = res.dist_ctx
    params = res.params
    x, y, doc_meta = unpacked.x, unpacked.y, unpacked.doc_meta
    cur_o_step = cur.active_o_pass
    step_tokens_here = int(x.size(0) * x.size(1))
    if cur_o_step.get("micro_batch") and int(cur_o_step["micro_batch"]) > step_tokens_here:
        cur_o_step = {**cur_o_step, "micro_batch": step_tokens_here}
    cur_mb_initial = int(cur_o_step.get("micro_batch") or step_tokens_here)
    # Disable single-rank OOM backoff in multi-GPU DDP/ZeRO-1: an asymmetric CUDA OOM on
    # Rank 0 (e.g. extra Rank-0 compile/EMA allocator overhead) causes Rank 0 to halve
    # micro_batch and retry while Rank 1 continues into all_reduce / grad_overlap buckets,
    # producing a silent infinite NCCL deadlock. Failing fast lets torchrun tear down cleanly
    # so the coordinator/operator can restart cleanly with a lower NOTHINGUP_MICRO_BATCH
    # across all ranks.
    is_distributed = dist_ctx is not None and dist_ctx.world_size > 1
    allow_oom_backoff = bool(
        not is_distributed
        and (
            step == sp.start_step
            or step in sp.boundary_steps
            or (sp.stretch_cfg is not None and step == sp.stretch_cfg["at_step"])
        )
    )
    cpu_rng_before = torch.get_rng_state() if allow_oom_backoff else None
    cuda_rng_before = torch.cuda.get_rng_state(dev) if (allow_oom_backoff and dev.type == "cuda") else None

    def _oom_reset() -> None:
        import gc

        from nothingup.kernel import quant_train as _qt

        _qt.restore_qat_weights(res.raw_model)
        if res.zero1_opt is not None and hasattr(res.zero1_opt, "_clear_overlap_hooks"):
            res.zero1_opt._clear_overlap_hooks()
        if res.cuda_graph_runner is not None:
            res.cuda_graph_runner.reset()
        if res.grad_buffer is not None:
            res.grad_buffer.zero_()
        res.raw_model.zero_grad(set_to_none=True)
        for p in params.values():
            p.grad = None
        cur.aux_last.clear()
        cur.mtp_last.clear()
        cur.decision_last.clear()
        if cpu_rng_before is not None:
            torch.set_rng_state(cpu_rng_before)
        if cuda_rng_before is not None and dev.type == "cuda":
            torch.cuda.set_rng_state(cuda_rng_before, dev)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if sp.want_compile:
            torch._dynamo.reset()

    def _oom_update_mb(next_mb: int) -> None:
        cur.active_o_pass = {**cur.active_o_pass, "micro_batch": int(next_mb)}
        cur.base_o_pass["micro_batch"] = int(next_mb)

    use_flat = res.grad_buffer is not None and not aux.split and res.zero1_opt is None and res.overlap is None

    def _fp8_ctx():
        if not cur.fp8_active:
            return contextlib.nullcontext()
        from nothingup.kernel import quant_train

        return quant_train.fp8_autocast_context(cur.fp8_recipe, sp.fp8_backend)

    def _forward_backward_attempt(mb_tokens: int):
        mr_try = T.micro_rows({**cur_o_step, "micro_batch": mb_tokens}, x.size(1), x.size(0))
        for p in params.values():
            p.grad = None
        if use_flat:
            res.grad_buffer.zero_()
        acc_grads_try: dict = {}  # the step's gradient, summed over its micro-steps in float32 (drain_grads)
        g_pull_try: dict[str, torch.Tensor] = {}
        n_micro_try = max(1, x.shape[0] // mr_try)
        dm_active = doc_meta
        if isinstance(dm_active, list) and len(dm_active) != n_micro_try:
            # Preserve document boundaries after OOM halving by splitting concatenated/list doc_meta
            # into per-microbatch tuples instead of silently dropping to quadratic dense fallback.
            if all(isinstance(el, tuple) and len(el) >= 4 for el in dm_active):
                total_rows_dm = sum(int(el[2].shape[0]) for el in dm_active if el[2] is not None)
                if total_rows_dm == x.shape[0] and sp.bg_doc_eos is not None:
                    d_cat = torch.cat([el[2] for el in dm_active], dim=0)
                    p_cat = torch.cat([el[3] for el in dm_active], dim=0)
                    dm_active = [
                        (None, None, d_cat[j * mr_try : (j + 1) * mr_try], p_cat[j * mr_try : (j + 1) * mr_try])
                        for j in range(n_micro_try)
                    ]
                else:
                    dm_active = None
            else:
                dm_active = None
        if aux.split:
            dm_split = dm_active[0] if isinstance(dm_active, list) else (dm_active if mr_try >= x.shape[0] else None)
            with _fp8_ctx():
                lm_t, pw_t, sl_t, g_pull_try = backward_split(
                    partial(
                        loss_fn,
                        sw=sched.sw,
                        hw=sched.hw,
                        rb=aux.rb,
                        on=sched.on,
                        pull=not sched.idle,
                        split=True,
                        lmask=None,
                        tk=aux.tk_batch,
                        doc_meta=dm_split,
                    ),
                    x,
                    y,
                    mr_try,
                    params,
                )
        elif res.cuda_graph_runner is not None and use_flat and aux.tk_batch is None and res.online_teacher is None:
            rows = x.shape[0]
            n_micro = max(1, rows // mr_try)
            tot_l, pws, sls = 0.0, [], []

            def _cg_micro(xs, ys, dm_s):
                with _fp8_ctx():
                    l_j, pw_j, sl_j = cast(
                        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                        loss_fn(
                            xs,
                            ys,
                            sw=sched.sw,
                            hw=sched.hw,
                            rb=aux.rb,
                            on=sched.on,
                            pull=not sched.idle,
                            doc_meta=dm_s,
                        ),
                    )
                    (l_j / n_micro).backward()
                    res.grad_buffer.drain_from(params)
                return l_j.detach(), pw_j.detach(), sl_j.detach()

            for j in range(n_micro):
                s = slice(j * mr_try, (j + 1) * mr_try) if n_micro > 1 else slice(None)
                if isinstance(dm_active, list) and j < len(dm_active):
                    dm_j = dm_active[j]
                elif dm_active is not None and n_micro == 1:
                    dm_j = dm_active
                elif dm_active is not None and not isinstance(dm_active, list):
                    dm_j = (None, None, dm_active[2][s], dm_active[3][s])
                else:
                    dm_j = None
                on_sig = (
                    tuple(bool(v) for v in sched.on.detach().cpu().tolist())
                    if isinstance(sched.on, torch.Tensor)
                    else sched.on
                )
                l_d, pw_d, sl_d = res.cuda_graph_runner.run_micro_step(
                    _cg_micro,
                    x[s],
                    y[s],
                    dm_j,
                    extra_sig=(n_micro, cur.fp8_active, cur.fp8_recipe, cur.mtp_weight, cur.mtp_token_frac, on_sig, sched.idle),
                )
                tot_l = tot_l + l_d
                pws.append(pw_d)
                sls.append(sl_d)
            lm_t, pw_t, sl_t = cast(torch.Tensor, tot_l / n_micro), torch.cat(pws), torch.stack(sls).mean(dim=0)
        elif not use_flat and aux.tk_batch is None and res.online_teacher is None and (dm_active is None or (not isinstance(dm_active, list) and mr_try >= x.shape[0])):
            _before_last = (
                partial(res.overlap.arm, acc_grads_try)
                if res.overlap is not None
                else (
                    partial(res.zero1_opt.arm_backward_hooks, local_weight=aux.local_w)
                    if (aux.use_zero1_overlap and res.zero1_opt is not None)
                    else None
                )
            )
            with _fp8_ctx():
                lm_t, pw_t, sl_t = backward_accumulated(
                    partial(loss_fn, sw=sched.sw, hw=sched.hw, rb=aux.rb, on=sched.on, pull=not sched.idle, doc_meta=dm_active),
                    x,
                    y,
                    mr_try,
                    params=None if aux.use_zero1_overlap else params,
                    into=None if aux.use_zero1_overlap else acc_grads_try,
                    before_last=_before_last,
                )
        else:
            # Micro-batch slice (x, y), optional top-K teacher targets, and per-micro-batch pre-split doc_meta
            rows = x.shape[0]
            n_micro = max(1, rows // mr_try)
            tot_l, pws, sls = 0.0, [], []
            # When assistant masking is active, weight each microbatch by its valid token share
            # so sparse assistant microbatches are never up-weighted relative to dense ones.
            mask_active = cur.active_phase_loss_mask == "assistant" or res.bg_loss_mask_fn is not None
            total_valid_tokens = float((y != -100).sum().item()) if mask_active else 0.0
            dtk_ce_acc = None
            dtk_kl_acc = None
            for j in range(n_micro):
                s = slice(j * mr_try, (j + 1) * mr_try) if n_micro > 1 else slice(None)
                tk_j = (aux.tk_batch[0][s], aux.tk_batch[1][s]) if aux.tk_batch is not None else None
                if isinstance(dm_active, list) and j < len(dm_active):
                    dm_j = dm_active[j]
                elif dm_active is not None and n_micro == 1:
                    dm_j = dm_active
                elif dm_active is not None and not isinstance(dm_active, list):
                    dm_j = (None, None, dm_active[2][s], dm_active[3][s])
                else:
                    dm_j = None
                if aux.use_zero1_overlap and res.zero1_opt is not None and j == n_micro - 1:
                    res.zero1_opt.arm_backward_hooks(into=acc_grads_try, local_weight=aux.local_w)
                with _fp8_ctx():
                    l_j, pw_j, sl_j = cast(
                        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                        loss_fn(
                            x[s],
                            y[s],
                            sw=sched.sw,
                            hw=sched.hw,
                            rb=aux.rb,
                            on=sched.on,
                            pull=not sched.idle,
                            tk=tk_j,
                            doc_meta=dm_j,
                        ),
                    )
                    if mask_active and total_valid_tokens > 0.0:
                        mb_valid = float((y[s] != -100).sum().item())
                        mb_weight = mb_valid / total_valid_tokens
                    else:
                        mb_weight = 1.0 / n_micro
                    if (res.dtk_reader is not None or res.online_teacher is not None) and "ce_t" in cur.dtk_last and "kl_t" in cur.dtk_last:
                        dtk_ce_acc = (
                            cur.dtk_last["ce_t"] * mb_weight
                            if dtk_ce_acc is None
                            else dtk_ce_acc + cur.dtk_last["ce_t"] * mb_weight
                        )
                        dtk_kl_acc = (
                            cur.dtk_last["kl_t"] * mb_weight
                            if dtk_kl_acc is None
                            else dtk_kl_acc + cur.dtk_last["kl_t"] * mb_weight
                        )
                    (l_j * mb_weight).backward()
                if use_flat:
                    res.grad_buffer.drain_from(params)
                elif not aux.use_zero1_overlap or j < n_micro - 1:
                    drain_grads(params, acc_grads_try)
                tot_l = tot_l + l_j.detach() * mb_weight
                pws.append(pw_j.detach())
                sls.append(sl_j.detach())
            if dtk_ce_acc is not None and dtk_kl_acc is not None:
                cur.dtk_last["ce_t"] = dtk_ce_acc.detach()
                cur.dtk_last["kl_t"] = dtk_kl_acc.detach()
            lm_t, pw_t, sl_t = cast(torch.Tensor, tot_l), torch.cat(pws), torch.stack(sls).mean(dim=0)
        return lm_t, pw_t, sl_t, acc_grads_try, g_pull_try

    from nothingup.kernel.train_helpers import run_with_oom_backoff

    loss_mean, per_window, sl, acc_grads, g_pull = run_with_oom_backoff(
        _forward_backward_attempt,
        cur_mb=cur_mb_initial,
        cur_ctx=int(x.size(1)),
        total_step_tokens=step_tokens_here,
        step=step,
        allow_backoff=allow_oom_backoff,
        oom_types=(torch.OutOfMemoryError,),
        on_oom_reset=_oom_reset,
        on_update_mb=_oom_update_mb,
        log=res.log,
        max_halvings=4,
    )
    overlapped = res.overlap is not None and res.overlap.into is not None
    if overlapped and res.overlap is not None:
        res.overlap.finish()  # every bucket summed across the cards and divided, written back into acc_grads
    owned_grads: dict[str, torch.Tensor] | None = None
    if res.zero1_opt is not None:
        if res.zero1_opt.has_overlap_handles():
            grads: dict[str, torch.Tensor] = {}
        else:
            grads = {
                k: (
                    acc_grads[k]
                    if k in acc_grads
                    else p.grad.float()
                    if p.grad is not None
                    else torch.zeros_like(p, dtype=torch.float32)
                )
                for k, p in params.items()
            }
        owned_grads, gnorm = res.zero1_opt.reduce_and_clip(grads, local_weight=aux.local_w)
        del grads
        grads = {}
    elif use_flat:
        res.grad_buffer.all_reduce(dist_ctx, local_weight=aux.local_w)
        if res.adapt is not None:
            res.adapt.after_backward()
            res.adapt.tick(
                step,
                float(cur.head_last["v"].mean()) if aux.rb.get("align") is not None and "v" in cur.head_last else None,
            )
        gnorm = res.grad_buffer.clip_norm(sp.grad_clip)
        grads = res.grad_buffer.as_dict()
    else:
        grads = {
            k: (
                acc_grads[k]
                if k in acc_grads
                else p.grad.float()
                if p.grad is not None
                else torch.zeros_like(p, dtype=torch.float32)
            )
            for k, p in params.items()
        }
        if not overlapped:
            if aux.local_w is not None:
                res.distributed_mod.all_reduce_weighted_grads(grads, aux.local_w, dist_ctx)
            else:
                res.distributed_mod.all_reduce_grads(grads, dist_ctx)  # the cards' mean, in float32 (a no-op on one card)
        if res.adapt is not None:
            if aux.split:
                parts_now = sl.detach().cpu().tolist()
                grads = res.adapt.combine(grads, g_pull, aux.aw_now, (float(per_window.mean()), parts_now[-1]))
            res.adapt.after_backward()
            res.adapt.tick(
                step,
                float(cur.head_last["v"].mean()) if aux.rb.get("align") is not None and "v" in cur.head_last else None,
            )
        gnorm = clip_grad_norm(grads, sp.grad_clip)

    has_mtp_loss = sp.mtp_depth > 0 and cur.mtp_weight > 0
    has_mtp_t = sp.mtp_depth > 0 and "t" in cur.mtp_last
    has_dtk_t = (res.dtk_reader is not None or res.online_teacher is not None) and "ce_t" in cur.dtk_last and "kl_t" in cur.dtk_last
    # the cross-entropy read apart from the objective when something else is in it: MTP heads, or a block's own
    # loss term (has_aux: a mixture of experts' balancing loss), so `loss` stays comparable with other runs
    ce_apart = has_mtp_loss or sp.has_aux
    is_dist = bool(dist_ctx is not None and dist_ctx.is_distributed)
    if aux.local_w is not None:
        loss_all = res.distributed_mod.all_reduce_weighted_mean(loss_mean, aux.local_w, dist_ctx)
        ce_t = res.distributed_mod.all_reduce_mean(per_window.mean(), dist_ctx) if ce_apart else loss_all
        mtp_t = res.distributed_mod.all_reduce_mean(cur.mtp_last["t"], dist_ctx) if has_mtp_t else None
        dtk_ce_t = (
            res.distributed_mod.all_reduce_weighted_mean(cur.dtk_last["ce_t"], aux.local_w, dist_ctx)
            if has_dtk_t
            else None
        )
        dtk_kl_t = (
            res.distributed_mod.all_reduce_weighted_mean(cur.dtk_last["kl_t"], aux.local_w, dist_ctx)
            if has_dtk_t
            else None
        )
    elif is_dist:
        # Pack all per-step scalar reductions into ONE tiny all-reduce collective instead of 2-3 separate ones.
        scalars = [loss_mean.detach().float().reshape(1)]
        if ce_apart:
            scalars.append(per_window.mean().detach().float().reshape(1))
        if has_mtp_t:
            scalars.append(cur.mtp_last["t"].detach().float().reshape(1))
        if has_dtk_t:
            scalars.append(cur.dtk_last["ce_t"].detach().float().reshape(1))
            scalars.append(cur.dtk_last["kl_t"].detach().float().reshape(1))
        reduced = res.distributed_mod.all_reduce_mean(torch.cat(scalars), dist_ctx)
        idx_r = 0
        loss_all = reduced[idx_r]
        idx_r += 1
        if ce_apart:
            ce_t = reduced[idx_r]
            idx_r += 1
        else:
            ce_t = loss_all
        if has_mtp_t:
            mtp_t = reduced[idx_r]
            idx_r += 1
        else:
            mtp_t = None
        if has_dtk_t:
            dtk_ce_t = reduced[idx_r]
            dtk_kl_t = reduced[idx_r + 1]
        else:
            dtk_ce_t = None
            dtk_kl_t = None
    else:
        loss_all = loss_mean
        ce_t = per_window.mean() if ce_apart else loss_all
        mtp_t = cur.mtp_last["t"] if has_mtp_t else None
        dtk_ce_t = cur.dtk_last["ce_t"] if has_dtk_t else None
        dtk_kl_t = cur.dtk_last["kl_t"] if has_dtk_t else None
    # Single packed GPU->CPU transfer per sync: finite check, scalars, and per-window CE arrive together
    # BEFORE optimizer/set_weights/EMA so those run asynchronously while CPU finishes bookkeeping.
    pack = [gnorm.detach().float().reshape(1), loss_all.detach().float().reshape(1), ce_t.detach().float().reshape(1)]
    if mtp_t is not None:
        pack.append(mtp_t.detach().float().reshape(1))
    if dtk_ce_t is not None and dtk_kl_t is not None:
        pack.append(dtk_ce_t.detach().float().reshape(1))
        pack.append(dtk_kl_t.detach().float().reshape(1))
    pack.append(per_window.detach().float().reshape(-1))
    packed_t = torch.cat(pack)
    return BackwardResult(
        loss_mean=loss_mean,
        per_window=per_window,
        sl=sl,
        grads=grads,
        owned_grads=owned_grads,
        gnorm=gnorm,
        loss_all=loss_all,
        ce_t=ce_t,
        mtp_t=mtp_t,
        packed_t=packed_t,
        has_mtp_t=has_mtp_t,
        dtk_ce_t=dtk_ce_t,
        dtk_kl_t=dtk_kl_t,
        has_dtk_t=bool(dtk_ce_t is not None and dtk_kl_t is not None),
    )


def apply_optimizer_and_ema(
    vctx: VoyageContext,
    bwd: BackwardResult,
    sched: ScheduleState,
    *,
    sync_now: bool,
    drain_pending_fn: Any = None,
) -> OptimizerStepResult:
    """Drain & validate sync scalars, apply optimizer (ZeRO-1 or AdamW/Muon), update model state & EMA, advance step."""
    sp = vctx.spec
    res = vctx.resources
    cur = vctx.cursor
    drained: list[dict] = []
    mtp_v: float | None = None
    dtk_ce_v: float | None = None
    dtk_kl_v: float | None = None
    gnorm_v = 0.0
    loss_all_v = 0.0
    ce_v = 0.0
    pw: list[float] = []
    if sync_now:
        assert drain_pending_fn is not None
        drained, packed = drain_pending_fn(bwd.packed_t)  # pending steps + current step in one single transfer
        gnorm_v, loss_all_v, ce_v = packed[0], packed[1], packed[2]
        idx_pk = 3
        if bwd.mtp_t is not None:
            mtp_v = packed[idx_pk]
            idx_pk += 1
        if bwd.dtk_ce_t is not None and bwd.dtk_kl_t is not None:
            dtk_ce_v = packed[idx_pk]
            dtk_kl_v = packed[idx_pk + 1]
            idx_pk += 2
        pw = packed[idx_pk:]
        if not (math.isfinite(gnorm_v) and math.isfinite(loss_all_v)):
            raise FloatingPointError(
                f"loss {loss_all_v} and gradient norm {gnorm_v} are not both finite at step {cur.step + 1}: "
                f"the weights were not updated"
            )
    if res.ema_cpu_runner is not None:
        res.ema_cpu_runner.wait_copy_done()
    muon_scales = None if (res.muon is None or res.muon.rms_match or not sp.mup_scales) else sp.mup_scales
    if res.zero1_opt is not None:
        assert bwd.owned_grads is not None
        res.zero1_opt.apply_owned(
            bwd.owned_grads,
            lr=sched.lr,
            muon_lr=res.muon.learning_rate if res.muon is not None else None,
            lr_scales=sp.mup_scales or None,
            muon_scales=muon_scales,
            inherit=sp.inherit,
            seed_mode=sp.seed.get("mode") if sp.seed else None,
            seed_lr_scale=float(sp.seed.get("lr_scale", 0.1)) if sp.seed else 0.1,
        )
    else:
        grads = bwd.grads
        if sp.inherit and sp.seed and sp.seed.get("mode") == "slow":
            s = float(sp.seed.get("lr_scale", 0.1))
            for k, mk in sp.inherit["mask"].items():
                grads[k].mul_(mk * s + (1.0 - mk))
        held = cur.sparse_hold
        if held is not None:  # sparse attention's warm phase: only the scorer moves
            for k in held:
                if k in grads:
                    grads[k].zero_()
        can_fuse_writeback = (
            not (sp.inherit and sp.seed and sp.seed.get("mode") == "freeze")
            and held is None
            and not sp.has_state
            and isinstance(res.opt, AdamW)
            and (res.muon is None or isinstance(res.muon, Muon))
            and res.opt.fused
            and res.opt.backend != "eager"
            and set(res.master.keys()) == set(res.params.keys())
            and all(k in grads for k in res.master)
        )
        cp_arg = res.params if can_fuse_writeback else None
        if res.muon is not None:
            res.muon.apply(
                {k: grads[k] for k in res.muon_keys if k in grads},
                res.master,
                lr_scales=muon_scales,
                ctx=res.dist_ctx,
                compute_params=cp_arg,
            )
            res.opt.apply(
                {k: g for k, g in grads.items() if k not in res.muon_keys},
                res.master,
                lr_scales=sp.mup_scales or None,
                compute_params=cp_arg,
            )
        else:
            res.opt.apply(
                grads,
                res.master,
                lr_scales=sp.mup_scales or None,
                compute_params=cp_arg,
            )
        if can_fuse_writeback:
            if hasattr(res.raw_model, "modules"):
                import nothingup.kernel.models.gpt_torch_ext  # noqa: F401 - avoid partial-import cycle
                from nothingup.kernel.models.gpt_torch_ext_primitives import invalidate_fused_cache

                invalidate_fused_cache(res.raw_model)
        else:
            if sp.inherit and sp.seed and sp.seed.get("mode") == "freeze":
                with torch.no_grad():
                    for k, mk in sp.inherit["mask"].items():
                        res.master[k].copy_(res.master[k] * (1.0 - mk) + sp.inherit["values"][k] * mk)
            if held is not None:
                with torch.no_grad():
                    for k, v in held.items():
                        res.master[k].copy_(v)
            set_weights(res.raw_model, res.master)
    if sp.has_state:
        is_dist = bool(res.dist_ctx is not None and res.dist_ctx.is_distributed)
        # a rule, not a gradient (a routing bias): after the weights move, the same on every card
        res.raw_model.update_state(
            (lambda t, op="mean": res.distributed_mod.all_reduce_op(t, res.dist_ctx, op)) if is_dist else None
        )
    cur.step += 1
    if sp.ema_cfg and cur.step >= sp.ema_start_step and cur.step % sp.ema_every == 0:
        with torch.no_grad():
            if res.ema_cpu_runner is not None:
                cur.ema_weights = res.ema_cpu_runner.step(res.master, sp.ema_decay)
            elif cur.ema_weights is None:
                cur.ema_weights = {k: v.detach().float().clone() for k, v in res.master.items()}
            else:
                ek = list(cur.ema_weights)
                if len(ek) > 1:
                    torch._foreach_lerp_(
                        [cur.ema_weights[k] for k in ek],
                        [res.master[k] for k in ek],
                        1.0 - sp.ema_decay,
                    )
                else:
                    for k in ek:
                        cur.ema_weights[k].lerp_(res.master[k], 1.0 - sp.ema_decay)
            cur.ema_updates += 1
    return OptimizerStepResult(
        drained=drained,
        gnorm_v=gnorm_v,
        loss_all_v=loss_all_v,
        ce_v=ce_v,
        mtp_v=mtp_v,
        pw=pw,
        dtk_ce_v=dtk_ce_v,
        dtk_kl_v=dtk_kl_v,
    )


def record_step_telemetry(
    vctx: VoyageContext,
    unpacked: UnpackedBatch,
    sched: ScheduleState,
    aux: AuxBatches,
    bwd: BackwardResult,
    opt_res: OptimizerStepResult,
    *,
    t0: float,
    sync_now: bool,
    compile_cache_mod: Any = None,
    step_profile_mod: Any = None,
) -> Any:
    """Update token counter, handle deferred sync, emit metrics/sieves/logs, heartbeat, and build `StepResult`."""
    from nothingup.kernel.trainer import StepResult

    sp = vctx.spec
    res = vctx.resources
    cur = vctx.cursor
    world_size = res.dist_ctx.world_size if res.dist_ctx is not None else 1
    used = int(unpacked.x.numel()) * world_size
    cur.tokens_seen += used
    step = cur.step
    rid = sp.run_id
    if not sync_now:  # an unread step (NOTHINGUP_SYNC_EVERY): its scalars wait on the GPU for the next sync
        cur.pending.append({
            "step": step,
            "t": bwd.packed_t,
            "n": int(bwd.packed_t.numel()),
            "has_mtp": bwd.mtp_t is not None,
            "has_dtk": bwd.has_dtk_t,
            "books": unpacked.batch.book_index,
            "lr": sched.lr,
            "used": used,
            "tokens_seen": cur.tokens_seen,
            "t0": t0,
        })
        if res.profiler is not None:
            res.profiler.after(step)
        if sp.want_compile and vctx.is_main and compile_cache_mod is not None and step == sp.start_step + compile_cache_mod.SAVE_AFTER:
            compile_cache_mod.save(rid, res.log)
        if vctx.is_main and res.run_state is not None:
            res.run_state.beat(rid, res.rec)
        return StepResult(
            loss=0.0,
            tokens=int(used),
            lr=float(sched.lr),
            extras={"step": step, "tokens_seen": cur.tokens_seen, "deferred_sync": 1.0},
        )
    if res.books is not None:
        res.books.add(unpacked.batch.book_index.tolist()[: len(opt_res.pw)], opt_res.pw)
    if (sp.mtp_depth > 0 and cur.mtp_weight > 0) or sp.has_aux:
        # Keep `loss` as pure next-token CE (apples-to-apples with non-MTP runs); log full objective as `loss/total`
        loss_v = opt_res.ce_v
    else:
        loss_v = (
            float(np.mean(opt_res.pw))
            if (sp.cw and sp.cw.get("alpha")) or sp.teach or sp.sc
            else opt_res.loss_all_v
        )
    if opt_res.dtk_ce_v is not None and opt_res.dtk_kl_v is not None:
        loss_v = opt_res.dtk_ce_v
        vals_dtk: tuple[float, float] | None = (opt_res.dtk_ce_v, opt_res.dtk_kl_v)
    elif (res.dtk_reader is not None or res.online_teacher is not None) and cur.dtk_last:
        ce_val = float(cur.dtk_last["ce_t"].item()) if "ce_t" in cur.dtk_last else float(cur.dtk_last["ce"])
        kl_val = float(cur.dtk_last["kl_t"].item()) if "kl_t" in cur.dtk_last else float(cur.dtk_last["kl"])
        loss_v = ce_val
        vals_dtk = (ce_val, kl_val)
    else:
        vals_dtk = None
    if res.dev is not None and res.dev.type == "cuda" and (step % T.METRICS_EVERY == 0 or step == 1):
        torch.cuda.synchronize(res.dev)
    dt = time.time() - t0
    if opt_res.drained:  # the steps since the last sync and this one share the time between the two syncs
        dt = (time.time() - opt_res.drained[0]["t0"]) / (len(opt_res.drained) + 1)
    if not math.isfinite(loss_v):
        raise FloatingPointError(f"loss is {loss_v} at step {step}")
    vals = T.step_vals(loss_v, sched.lr, dt, used, cur.tokens_seen)
    if vals_dtk is not None:
        vals["distill/ce"] = vals_dtk[0]
        vals["distill/kl"] = vals_dtk[1]
        vals["loss/total"] = opt_res.loss_all_v
    if opt_res.mtp_v is not None:
        vals["mtp/loss"] = opt_res.mtp_v
    if opt_res.mtp_v is not None or sp.has_aux:
        vals["loss/total"] = opt_res.loss_all_v
    if sp.decision_slots and cur.decision_last:
        vals["decision/ce"] = float(cur.decision_last["ce"].item())
        vals["decision/emd"] = float(cur.decision_last["emd"].item())
        vals["decision/n_triggers"] = float(cur.decision_last["n_triggers"].item())
    if res.curriculum_ctrl is not None:
        vals["phase/index"] = float(res.curriculum_ctrl.phase_for_step(max(0, step - 1)).index)
    if res.aligner is not None and res.adapt is not None:  # the circuit's weight and its distance from the teacher (the last of the parts)
        vals["align/weight"] = aux.aw_now
        if aux.rb.get("align") is not None:
            vals["align/loss"] = bwd.sl.detach().cpu().tolist()[-1]
        if step % align_adapt.LOG_HEADS == 0 or step == 1:  # each head's distance and weight (21 November)
            if aux.rb.get("align") is not None and "v" in cur.head_last:
                for (li, hi), v in zip(res.aligner.slots, cur.head_last["v"].cpu().tolist(), strict=True):
                    vals[f"align/head/{li}.{hi}"] = v
            for (li, hi), v in zip(res.aligner.slots, aux.hw_align, strict=True):
                vals[f"align/w/{li}.{hi}"] = v
            for k, v in res.adapt.last.items():
                vals[f"align/{k}"] = v
            if res.adapt.method == "gate":
                vals["align/clock"] = res.adapt.clock
    if sp.sc:
        T.scaffold_vals(
            vals,
            sp.sc,
            step=step,
            total=sp.total_steps,
            sw=sched.sw,
            hw_list=sched.hw_list,
            staged=sp.staged,
            parts=bwd.sl.detach().cpu().tolist(),
            idle=sched.idle,
            probing=sp.probing,
            riddle_cfg=sp.riddle_cfg,
        )
    if res.profiler is not None:
        res.profiler.after(step)
    if sp.want_compile and vctx.is_main and compile_cache_mod is not None and step == sp.start_step + compile_cache_mod.SAVE_AFTER:
        compile_cache_mod.save(rid, res.log)
    if step % T.METRICS_EVERY == 0 or step == 1:
        with torch.no_grad():
            vals["grad_norm"] = opt_res.gnorm_v
            vals["mem_gb"] = peak_memory_gb(res.dev) if res.dev is not None else 0.0
            if res.zero1_opt is not None:
                assert bwd.owned_grads is not None
                full_m_cpu, full_g_cpu = res.zero1_opt.gather_metrics_state(bwd.owned_grads)
                if vctx.is_main:
                    vals["param_norm"] = math.sqrt(sum(_sq(p) for p in full_m_cpu.values()))
                    if res.sieves is not None:
                        res.sieves.read(vals, step, full_g_cpu, full_m_cpu)
                else:
                    vals["param_norm"] = 0.0
                del full_m_cpu, full_g_cpu
            else:
                vals["param_norm"] = math.sqrt(sum(_sq(p) for p in res.master.values()))
                if res.sieves is not None:
                    res.sieves.read(vals, step, bwd.grads, res.master)  # the norms per group (train_common.Sieves)
        if res.books is not None:
            T.data_vals(vals, res.stream, unpacked.batch, res.books)  # the stage, the families, the loss per book
        mtp_s = f" mtp {opt_res.mtp_v:.4f}" if opt_res.mtp_v is not None else ""
        tflops = step_profile_mod.tflops_6n(sp.n_params, vals["tokens_per_s"]) if step_profile_mod is not None else 0.0
        res.log(
            f"step {step}/{sp.total_steps} loss {loss_v:.4f}{mtp_s} lr {sched.lr:.2e} "
            f"{vals['tokens_per_s']:.0f} tok/s mem {vals['mem_gb']:.1f} GB "
            f"{tflops:.1f} TFLOP/s (6N)"  # the log's only: a clock reading
        )
    bwd.owned_grads = None
    if vctx.is_main:
        if res.buf is not None:
            for p_ in opt_res.drained:  # the unread steps' rows, in order, before this step's
                has_p_dtk = p_.get("dtk_ce") is not None and p_.get("dtk_kl") is not None
                row_loss = (
                    p_["dtk_ce"]
                    if has_p_dtk
                    else (p_["ce"] if (p_["mtp"] is not None or sp.has_aux) else p_["loss_all"])
                )
                row = T.step_vals(row_loss, p_["lr"], dt, p_["used"], p_["tokens_seen"])
                if has_p_dtk:
                    row["distill/ce"] = p_["dtk_ce"]
                    row["distill/kl"] = p_["dtk_kl"]
                    row["loss/total"] = p_["loss_all"]
                if p_["mtp"] is not None:
                    row["mtp/loss"] = p_["mtp"]
                if p_["mtp"] is not None or sp.has_aux:
                    row["loss/total"] = p_["loss_all"]
                res.buf.add(rid, p_["step"], row)
            res.buf.add(rid, step, vals)
        if res.run_state is not None:
            res.run_state.beat(rid, res.rec)

    cur.last_xy = (unpacked.x, unpacked.y)
    return StepResult(
        loss=float(loss_v),
        tokens=int(used),
        lr=float(sched.lr),
        extras={"step": step, "tokens_seen": cur.tokens_seen},
    )


def train(
    spec: dict, prep, rec: Any = None, stop_after: int | None = None, log=None
) -> dict:
    """train.train on PyTorch: train (or resume) the run this spec describes."""
    refuse_unsupported(spec)  # before any work: a key this loop would pass over is a refusal, never a silent drift
    MetricBuffer, flush_every = _ledger.MetricBuffer, _ledger.flush_every

    rec = rec or recorder()
    buf = MetricBuffer(rec, every=flush_every(spec))  # the per-step metrics, as train.train writes them (item 4)
    with T.stoppable():  # SIGTERM/SIGHUP: checkpoint the step under way and stop, as train.train (item 10)
        try:
            return _train(spec, prep, rec, buf, stop_after, log)
        except BaseException:
            buf.flush_quietly()
            raise


def _has_token_subsequence_mask(seq: torch.Tensor, marker_seq: tuple[int, ...]) -> torch.Tensor:
    """Return bool `(B, T)` tensor marking start positions of exact `marker_seq` occurrences in `seq`."""
    B, T = seq.shape
    L = len(marker_seq)
    if L == 0 or T < L:
        return torch.zeros((B, T), dtype=torch.bool, device=seq.device)
    m_t = torch.tensor(marker_seq, dtype=seq.dtype, device=seq.device)
    if L == 1:
        return seq == m_t[0]
    win = seq.unfold(dimension=1, size=L, step=1)
    hit_starts = (win == m_t).all(dim=-1)
    pad = torch.zeros((B, L - 1), dtype=torch.bool, device=seq.device)
    return torch.cat([hit_starts, pad], dim=1)


def _encode_kd_skip_markers(tok: Any, markers: Any) -> list[tuple[int, ...]]:
    """Encode string `kd_skip_markers` into deduplicated non-empty token ID tuples.

    Includes common byte-BPE leading (`""`, `" "`, `"\\n"`, `">"`) and trailing (`""`, `"\\n"`)
    boundary variants so markers adjacent to whitespace, newlines, or tags (e.g. `<policy>\\n`,
    `<question><policy>\\n`, `" ostrom_audit_v1"`, `<voice_ce_only>\\n` where `>\\n` merges into
    one BPE token) always match exact Dolma2 merges inside packed 8K windows.
    """
    if not markers:
        return []
    out: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for raw in markers:
        txt = str(raw or "")
        if not txt:
            continue
        for pre in ("", " ", "\n", ">"):
            for suf in ("", "\n"):
                v = f"{pre}{txt}{suf}"
                try:
                    ids = tok.encode(v, add_special_tokens=False)
                except TypeError:
                    ids = tok.encode(v)
                tup = tuple(int(i) for i in ids)
                if tup and tup not in seen:
                    seen.add(tup)
                    out.append(tup)
    return out


def _build_selective_kd_mask(
    x: torch.Tensor,
    y: torch.Tensor,
    phase_span_ids: dict[str, set[int]] | None,
    *,
    ce_only_base_replay: bool = True,
    skip_marker_token_seqs: list[tuple[int, ...]] | tuple[tuple[int, ...], ...] | None = None,
) -> torch.Tensor | None:
    """Return float32 `(B, T)` KD mask (`1.0` = KD+CE active, `0.0` = pure CE only).

    Evaluates each `<eos>`-delimited document segment independently when `eos_ids` is present in
    `phase_span_ids` (falling back to whole-row evaluation when no `<eos>` appears in a window).
    Zeros KD weight (`0.0`) on:
      (a) raw Stage-2 base-replay docs/rows with zero `assistant_starts` tokens (`ce_only_base_replay=True`), and
      (b) any doc/row matching any token subsequence in `skip_marker_token_seqs` (e.g. Watchdog `<policy>`,
          `ostrom_audit_v1`, or `<voice_ce_only>`), preventing teacher sycophancy/refusal/slop contagion.
    """
    markers = [tuple(int(i) for i in m) for m in (skip_marker_token_seqs or ()) if m]
    a_starts = sorted(int(i) for i in ((phase_span_ids or {}).get("assistant_starts") or ()))
    use_replay = bool(ce_only_base_replay and a_starts)
    if not use_replay and not markers:
        return None

    B, T = x.shape
    eos_ids = sorted(int(i) for i in ((phase_span_ids or {}).get("eos_ids") or ()))
    if eos_ids and T > 0:
        eos_t = torch.tensor(eos_ids, dtype=x.dtype, device=x.device)
        is_eos_x = torch.isin(x, eos_t)
    else:
        is_eos_x = torch.zeros((B, T), dtype=torch.bool, device=x.device)

    if use_replay:
        a_starts_t = torch.tensor(a_starts, dtype=x.dtype, device=x.device)
        # Never bleed the first token of doc_{k+1} (in `y` at `x == eos`) backward into doc_k.
        has_start = torch.isin(x, a_starts_t) | (torch.isin(y, a_starts_t) & (~is_eos_x))
    else:
        has_start = torch.ones((B, T), dtype=torch.bool, device=x.device)

    has_skip = torch.zeros((B, T), dtype=torch.bool, device=x.device)
    for mseq in markers:
        has_skip = has_skip | _has_token_subsequence_mask(x, mseq)

    if not eos_ids or T == 0:
        row_ok = (has_start.any(dim=1, keepdim=True) if use_replay else torch.ones((B, 1), dtype=torch.bool, device=x.device)) & (
            ~has_skip.any(dim=1, keepdim=True)
        )
        return row_ok.expand_as(x).to(torch.float32)

    is_new_doc = torch.zeros((B, T), dtype=torch.bool, device=x.device)
    if T > 1:
        is_new_doc[:, 1:] = is_eos_x[:, :-1]
    if not bool(is_new_doc.any().item()):
        row_ok = (has_start.any(dim=1, keepdim=True) if use_replay else torch.ones((B, 1), dtype=torch.bool, device=x.device)) & (
            ~has_skip.any(dim=1, keepdim=True)
        )
        return row_ok.expand_as(x).to(torch.float32)

    doc_ids = is_new_doc.to(torch.long).cumsum(dim=1)
    max_doc = int(doc_ids.max().item()) + 1
    if use_replay:
        doc_has_start = torch.zeros((B, max_doc), dtype=torch.float32, device=x.device)
        doc_has_start.scatter_add_(1, doc_ids, has_start.to(torch.float32))
        seg_ok = doc_has_start > 0
    else:
        seg_ok = torch.ones((B, max_doc), dtype=torch.bool, device=x.device)
    if markers:
        doc_has_skip = torch.zeros((B, max_doc), dtype=torch.float32, device=x.device)
        doc_has_skip.scatter_add_(1, doc_ids, has_skip.to(torch.float32))
        seg_ok = seg_ok & (doc_has_skip == 0)
    return seg_ok.to(torch.float32).gather(1, doc_ids)


def _build_kd_replay_mask(
    x: torch.Tensor,
    y: torch.Tensor,
    phase_span_ids: dict[str, set[int]] | None,
) -> torch.Tensor | None:
    """Backward-compatible wrapper disabling KD (`0.0`) strictly on raw base-replay docs."""
    return _build_selective_kd_mask(x, y, phase_span_ids, ce_only_base_replay=True, skip_marker_token_seqs=None)


def _train(spec: dict, prep, rec: Any, buf, stop_after: int | None, log) -> dict:
    """train's loop; `buf` holds the per-step metrics until they are flushed (train._train's rules)."""
    from nothingup.kernel import distributed, megashards, object_store, rl_runner, train_common
    from nothingup.kernel.models import packing

    dist_ctx = distributed.init_distributed()
    try:
        if rl_runner.is_rl_spec(spec):
            return rl_runner.run_chartered_rl_voyage(spec, prep, rec, buf, stop_after, log, dist_ctx)
        return _train_body(
            spec, prep, rec, buf, stop_after, log, dist_ctx, distributed, megashards, object_store, train_common, packing
        )
    finally:
        distributed.cleanup_distributed(dist_ctx)


def _train_body(
    spec: dict,
    prep,
    rec: Any,
    buf,
    stop_after: int | None,
    log,
    dist_ctx,
    distributed,
    megashards,
    object_store,
    train_common,
    packing,
) -> dict:
    from nothingup.kernel import distributed

    rid = T.run_id(spec)
    # Only a run from before launch rows that has really trained may keep the historical AdamW fallback
    # for an incomplete optim.muon block. A row in the box's ledger is not proof: the coordinator puts one there.
    legacy_resume = train_common.legacy_resume_allowed(spec, rec)
    log = log or (T.Log(paths.runs_dir() / f"{rid}.log") if dist_ctx.is_main else (lambda *_a: None))
    buf.log = log
    o, m = spec["optim"], spec["model"]
    precision = o.get("precision", "bf16")
    tok = prep.tokeniser
    ms_dir = spec["data"].get("megashards")
    stream = train_common.build_stream(
        spec,
        prep,
        cards=(dist_ctx.rank, dist_ctx.world_size),
        barrier_fn=lambda: distributed.barrier(dist_ctx),
    )
    total = stream.total_steps

    dev = distributed.device_for(dist_ctx)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    raw_model = build_model(spec, tok.vocab_size, dev)
    raw_model.grad_checkpoint = bool(o.get("grad_checkpoint", False))
    counts = raw_model.parameter_counts()
    from nothingup.kernel import execution as execution_mod

    exec_profile = execution_mod.resolve_execution_profile(
        spec,
        world_size=dist_ctx.world_size,
        total_params=int(counts.get("total") or 0),
    )
    if exec_profile.selective_ckpt == "ffn_only":
        raw_model.grad_checkpoint = False
        if hasattr(raw_model, "grad_checkpoint_mode"):
            raw_model.grad_checkpoint_mode = "ffn_only"
    elif exec_profile.selective_ckpt == "cheap_ops":
        raw_model.grad_checkpoint = True
        if hasattr(raw_model, "grad_checkpoint_mode"):
            raw_model.grad_checkpoint_mode = "selective"
    elif exec_profile.selective_ckpt == "full":
        raw_model.grad_checkpoint = True
        if hasattr(raw_model, "grad_checkpoint_mode"):
            raw_model.grad_checkpoint_mode = "full"
    else:
        ck_on = bool(o.get("grad_checkpoint", False))
        raw_model.grad_checkpoint = ck_on
        if hasattr(raw_model, "grad_checkpoint_mode"):
            raw_model.grad_checkpoint_mode = "full" if ck_on else "off"
    _exec_prof_token = execution_mod._ACTIVE_PROFILE.set(exec_profile)
    unaligned = execution_mod.check_tensor_core_alignment(raw_model, exec_profile.tensor_core_align)
    if unaligned:
        execution_mod._ACTIVE_PROFILE.reset(_exec_prof_token)
        raise UnsupportedSpec(
            f"execution.tensor_core_align={exec_profile.tensor_core_align}: "
            f"{len(unaligned)} unaligned linear(s): {', '.join(unaligned[:4])}"
        )
    master = {k: p.detach().float().clone() for k, p in raw_model.named_parameters()}
    # (3 December) training state that is not a weight (GPTExt.state_tensors, a routing bias) and loss terms a block adds
    # itself (GPTExt.has_aux, a mixture of experts' balancing loss): both False for every model before that date
    has_state = bool(raw_model.state_tensors()) if hasattr(raw_model, "state_tensors") else False
    has_aux = bool(raw_model.has_aux()) if hasattr(raw_model, "has_aux") else False
    raw_model.to(compute_dtype(precision))
    mup_scales = dict(raw_model.mup_lr_scales()) if hasattr(raw_model, "mup_lr_scales") else {}
    apply_lr_scale_overrides(master, mup_scales, o, log=log)
    opt_fused = (
        (dev.type == "cuda" and os.environ.get("NOTHINGUP_TORCH_FUSED", "1") != "0")
        if exec_profile.fused_optimizer == "auto"
        else (exec_profile.fused_optimizer != "eager")
    )
    opt = AdamW(
        o["lr"],
        o["betas"],
        o["weight_decay"],
        fused=opt_fused,
        backend=exec_profile.fused_optimizer,
    )
    muon, muon_keys = make_muon(
        o,
        master,
        log,
        allow_legacy_missing=legacy_resume,
        ortho_method=exec_profile.muon_ortho,
    )
    if muon is not None and muon.rms_match and mup_scales:
        log(
            "Muon rms_match already scales 2-D updates by width: skipping model.mup 1/width_mult "
            "lr_scales on Muon parameters to avoid double-scaling LR and weight decay"
        )

    # Open cloud object store (Azure Blob / R2 / S3) on main rank for auto-resume + async checkpoint uploads
    cloud_store = object_store.open_store() if dist_ctx.is_main else None

    start, tokens_seen, wall_before = 0, 0, 0.0
    ckpt = T.latest_checkpoint(rid)
    if cloud_store is not None:
        if ckpt is None:
            _maybe_pull_cloud_checkpoint(rid, cloud_store, log)
        else:  # a checkpoint carried from home may be older than what the last box committed: the newer one wins
            _pull_newer_cloud_checkpoint(rid, cloud_store, ckpt, log)
    if dist_ctx.is_distributed:
        distributed.barrier(dist_ctx)  # every card reads what the main card has just pulled
    ckpt = T.latest_checkpoint(rid)
    resumed_state: dict = {}
    seed = spec.get("seeded_from")
    inherit = None
    if seed:
        if cloud_store is not None:
            _maybe_pull_seed_cloud_checkpoint(seed, cloud_store, log)
        if dist_ctx.is_distributed:
            distributed.barrier(dist_ctx)
        grown, inherit = seeded_master(spec, seed, master, tok.vocab_size, log, tokeniser_id=tok.id)
        if ckpt is None:
            master = grown
    handed = None
    if spec.get("transplant") and ckpt is None:
        master, handed = transplant_heads(spec, master, log)
    dist_strategy = exec_profile.dist_strategy
    if dist_strategy not in ("ddp", "zero1"):
        raise UnsupportedSpec(f"NOTHINGUP_DIST_STRATEGY={dist_strategy}: the torch loop supports ddp or zero1")
    use_zero1 = dist_strategy == "zero1"
    flat_ckpt: dict[str, np.ndarray] | None = None
    if ckpt is not None:
        st = train_common.checkpoint_state(ckpt, tok.id)  # refused when its tokeniser is not this sailing's
        resumed_state = st
        start, tokens_seen, wall_before = st["step"], st["tokens_seen"], st["wall_seconds"]
        # state that is not a weight (a routing bias) rides in model.safetensors but stays out of the master weights
        master, ckpt_state = split_state(raw_model, load_master(ckpt, dev))
        set_state(raw_model, ckpt_state)
        flat_ckpt = load_flat(ckpt / "optimizer.safetensors")
        if not use_zero1:
            opt.load_flat(flat_ckpt, dev)
            if muon is not None:
                muon.load_flat(flat_ckpt, dev)
        if dist_ctx.is_main:
            rec.truncate_after(rid, start)
        log(f"resuming {rid[:12]} from {ckpt.name}")
    distributed.broadcast_from_main(master, dist_ctx)  # every card from the main card's weights (a no-op on one card)
    set_weights(raw_model, master)
    if ckpt is None and seed and bool(seed.get("inherit_optimizer")):
        inherited_opt = load_seed_optimizer(seed, opt, muon, dev, log, use_zero1=use_zero1, master=master)
        if not inherited_opt and int(o.get("warmup_steps") or 0) == 0:
            o["warmup_steps"] = 64
            log("seeded_from: optimizer state unavailable; automatically enforcing warmup_steps=64 cold-start guard")
    sieves_init_master = (
        {k: v.detach().float().cpu().clone() for k, v in master.items()}
        if (use_zero1 or exec_profile.ema_device == "cpu")
        else None
    )
    raw_model.train()
    # Enable FP8 *before* Zero1ShardedOptimizer construction so ZeRO-1 binds final parameter objects.
    init_fp8_recipe: str | None = None
    if o.get("fp8"):
        from nothingup.kernel import quant_train

        try:
            fp8_name = quant_train.select_fp8_recipe(
                requested=o["fp8"], width=int(m["width"]), backend=exec_profile.fp8_backend, log=log
            )
            n_fp8, n_lin, share = quant_train.enable_fp8(
                raw_model, recipe=fp8_name, backend=exec_profile.fp8_backend
            )
            init_fp8_recipe = fp8_name
        except (RuntimeError, ValueError) as e:
            raise UnsupportedSpec(str(e)) from e
        log(f"FP8 linear training ({fp8_name}, backend={exec_profile.fp8_backend}): {n_fp8} of {n_lin} linears inside the layers, {share:.0%} of their "
            "weights (the rest stay bf16: a side not a multiple of 16)")  # fmt: skip
        if share < 0.99:
            log(
                f"WARNING: FP8 coverage on {m.get('preset')} is {share:.1%} (< 99%); ensure width and SwiGLU "
                f"intermediate dim (ffn_ratio, e.g. 2.7 or 2.75) are multiples of 16/64/128 for Tensor Core saturation"
            )
    zero1_opt: Zero1ShardedOptimizer | None = None
    if use_zero1:
        z1: Zero1ShardedOptimizer = distributed.Zero1ShardedOptimizer(
            dict(raw_model.named_parameters()),
            dist_ctx,
            initial_master=master,
            lr=float(o["lr"]),
            betas=tuple(o["betas"]),
            weight_decay=float(o["weight_decay"]),
            grad_clip=float(o["grad_clip"]),
            muon_keys=muon_keys,
            muon_lr=float(muon.learning_rate) if muon is not None else 0.02,
            muon_momentum=float(muon.momentum) if muon is not None else 0.95,
            muon_weight_decay=float(muon.weight_decay) if muon is not None else 0.01,
            muon_nesterov=bool(muon.nesterov) if muon is not None else True,
            muon_ns_steps=int(muon.ns_steps) if muon is not None else None,
            muon_rms_match=bool(muon.rms_match) if muon is not None else False,
            muon_decoupled_wd=bool(muon.decoupled_wd) if muon is not None else False,
            muon_ortho=exec_profile.muon_ortho,
            fused_optimizer=exec_profile.fused_optimizer,
            owner_model=raw_model,
        )
        if flat_ckpt is not None:
            z1.load_flat_np(flat_ckpt, dev)
        master = z1.master  # free unowned FP32 master weights on every rank
        log(
            f"ZeRO-1 sharded optimizer enabled: rank {dist_ctx.rank}/{dist_ctx.world_size} owns "
            f"{len(z1.owned_keys)}/{len(z1.all_keys)} tensors"
        )
        zero1_opt = z1
    qat_cfg = o.get("qat")
    qat_enabled = False
    qat_start_step = (
        int(total * float(qat_cfg.get("start_frac", 0.9)))
        if isinstance(qat_cfg, dict)
        else (int(total * 0.9) if qat_cfg else total + 1)
    )
    model = raw_model

    _ck = spec.get("checkpoint") or {}
    ckpt_uploader = (
        object_store.AsyncCheckpointUploader(
            cloud_store, rid, log=log, keep_last=_ck.get("cloud_keep_last"), keep_every=int(_ck.get("keep_every") or 0)
        )
        if cloud_store
        else None
    )  # `cloud_keep_last` is opt-in: with none, nothing is ever deleted from the bucket

    run_state = cast(Any, protocols.get_hook("run_state_mod"))()

    if dist_ctx.is_main:
        train_common.record_start(
            spec,
            rid,
            prep,
            stream,
            counts,
            rec,
            log,
            start=start,
            handed=handed,
            # the megashard ARTIFACT is for a stream that IS a megashard reader (it carries `.manifest`); `data.mix`
            # ("rows"/true) is the classic mixed reader, whose stream has none (1 Dec: every torch box died on it)
            megashards=bool(ms_dir or hasattr(stream, "manifest")),
            hardware=hardware(dev) + (f" x{dist_ctx.world_size}" if dist_ctx.is_distributed else ""),
        )

    log(
        f"run {rid} ({spec.get('name')}): {m['preset']} {counts}, {total} steps x "
        f"{stream.tokens_per_step} tokens, {stream.unique_tokens} unique tokens/pass; "
        f"torch on {dev} (world={dist_ctx.world_size})"
    )
    # the tokens one pass reads on this box (26 November): NOTHINGUP_MICRO_BATCH, set by the charter's pass trial on the box,
    # in place of `optim.micro_batch`. A machine setting, not the voyage's: the batch, the steps and the schedule are
    # the spec's, and with the micro-steps summed in float32 (drain_grads) the gradient is the same whatever the passes.
    o_pass = dict(o)
    if os.environ.get("NOTHINGUP_MICRO_BATCH"):
        o_pass["micro_batch"] = int(os.environ["NOTHINGUP_MICRO_BATCH"])
    elif not o_pass.get("micro_batch") and dev.type == "cuda":
        # Defensive cap when both optim.micro_batch and NOTHINGUP_MICRO_BATCH are unset (e.g. pass_trial skipped):
        # never start a 1-pass micro-step above max(ctx, 16384) tokens on CUDA (prevents 524k-token instant OOM at 8k ctx).
        ctx0 = int(m["context"])
        card_bt0 = max(1, stream.tokens_per_step // ctx0) // dist_ctx.world_size * ctx0
        safe_cap = max(ctx0, 16384)
        if card_bt0 > safe_cap and card_bt0 % safe_cap == 0:
            o_pass["micro_batch"] = safe_cap
        elif card_bt0 > ctx0 and card_bt0 % ctx0 == 0:
            o_pass["micro_batch"] = ctx0
    rows_here = max(1, stream.tokens_per_step // int(m["context"])) // dist_ctx.world_size
    if dist_ctx.is_distributed and (stream.tokens_per_step // int(m["context"])) % dist_ctx.world_size:
        raise UnsupportedSpec(f"{stream.tokens_per_step // int(m['context'])} windows a step do not share evenly over "
                              f"{dist_ctx.world_size} cards")  # fmt: skip
    T.micro_rows(o_pass, int(m["context"]), rows_here)  # refused here, before a step, if the passes do not divide the card's windows
    if (m.get("stretch") or {}).get("to"):
        # the long windows too (27 November): each card's share of them, and this box's pass size, checked before the
        # first step rather than found out at the stretch, most of the way through the voyage
        to = int(m["stretch"]["to"])
        rows_to = max(1, stream.tokens_per_step // to)
        if rows_to % dist_ctx.world_size:
            raise UnsupportedSpec(f"the stretch's {rows_to} windows of {to} a step do not share evenly over {dist_ctx.world_size} cards")
        try:
            T.micro_rows(o_pass, to, rows_to // dist_ctx.world_size)
        except ValueError as e:
            raise UnsupportedSpec(f"model.stretch to {to}: {e}") from e
    for ph_raw in spec.get("phases") or ():
        ph_d = ph_raw.to_raw_dict() if hasattr(ph_raw, "to_raw_dict") else dict(ph_raw)
        ph_ctx = int(ph_d.get("context") or m["context"])
        ph_bt = int(ph_d.get("batch_tokens") or stream.tokens_per_step)
        rows_ph = max(1, ph_bt // ph_ctx)
        if dist_ctx.is_distributed and rows_ph % dist_ctx.world_size:
            raise UnsupportedSpec(
                f"phase {ph_d.get('name')!r}: {rows_ph} windows of {ph_ctx} a step do not share evenly over {dist_ctx.world_size} cards"
            )
        ph_o = {**o_pass, "micro_batch": int(ph_d["micro_batch"])} if ph_d.get("micro_batch") else o_pass
        # Cap micro_batch to per-card batch tokens when context stretches so 1 pass = full local batch cleanly
        card_bt = (rows_ph // dist_ctx.world_size) * ph_ctx
        if ph_o.get("micro_batch") and int(ph_o["micro_batch"]) > card_bt:
            ph_o = {**ph_o, "micro_batch": card_bt}
        try:
            T.micro_rows(ph_o, ph_ctx, rows_ph // dist_ctx.world_size)
        except ValueError as e:
            raise UnsupportedSpec(f"phase {ph_d.get('name')!r} (context {ph_ctx}): {e}") from e
    if o_pass.get("micro_batch"):
        log(
            f"gradient accumulation: {int(o_pass['micro_batch'])} tokens a micro-step"
            + (f" (NOTHINGUP_MICRO_BATCH; the spec says {o.get('micro_batch')})" if o_pass is not o else "")
            + f", summed in float32; the effective batch stays {stream.tokens_per_step} tokens"
        )
    wire_bf16 = dist_ctx.is_distributed and (
        distributed.grad_comm_dtype() != torch.float32 or exec_profile.grad_comm_dtype == "bf16"
    )
    grad_overlap_on = _resolve_grad_overlap_on(
        is_distributed=dist_ctx.is_distributed,
        use_zero1=use_zero1,
        grad_overlap=exec_profile.grad_overlap,
        env_overlap_wanted=distributed.overlap_wanted(),
    )
    muon_shared = muon is not None and distributed.muon_shard_wanted(dist_ctx) and not use_zero1
    if dist_ctx.is_distributed:
        log(f"{dist_ctx.world_size} cards, {rows_here} windows each a step; gradients averaged in float32"
            + ("; ZeRO-1 sharded master & optimizer" if use_zero1 else "")
            + ("; sent between the cards in bf16 (NOTHINGUP_GRAD_DTYPE): no longer the one-card gradient to the last bit" if wire_bf16 else "")
            + ("; Muon's Newton-Schulz passes shared over the cards (NOTHINGUP_MUON_SHARD)" if muon_shared else ""))  # fmt: skip
    if dist_ctx.is_main and (o_pass is not o or dist_ctx.is_distributed or use_zero1 or "execution" in spec):
        rec.artifact(rid, start, "machine", "", "", json.dumps({
            "cards": dist_ctx.world_size, "micro_batch": o_pass.get("micro_batch"), "spec_micro_batch": o.get("micro_batch"),
            **exec_profile.to_machine_artifact(),
            **({"grad_overlap_active": True} if grad_overlap_on else {}),
            **({"grad_dtype": "bf16"} if wire_bf16 else {}), **({"muon_shard": True} if muon_shared else {})}))  # fmt: skip

    cw = o.get("copy_weight")
    markers = (
        torch.as_tensor(T.conclusion_ids(tok), dtype=torch.long, device=dev)
        if cw and cw.get("kind") == "conclusion"
        else None
    )
    if markers is not None:
        log(f"conclusion-weighted tack: {markers.numel()} marker pieces, alpha {cw['alpha']}")
    teach = o.get("teacher")
    teacher = load_teacher(teach, spec, tok.vocab_size, log) if teach else None
    dtk_cfg = o.get("distill_topk")
    dtk_online_cfg = o.get("distill_online")
    if dtk_cfg and dtk_online_cfg:
        raise UnsupportedSpec("optim.distill_topk and optim.distill_online are mutually exclusive")
    dtk_reader = None
    online_teacher = None
    dtk_alpha, dtk_temp = 0.5, 1.0
    dtk_alpha_end: float | None = None
    dtk_anneal_end_frac = 1.0
    dtk_kl_mode, dtk_jsd_beta = "forward", 0.5
    dtk_conf_gate = "none"
    dtk_base_replay_kd_mode = "kd"
    dtk_selective_kd_mode = "all"
    dtk_skip_marker_seqs: list[tuple[int, ...]] = []
    dtk_remap_im_end = False
    dtk_teacher_im_end_id = 100265
    dtk_student_end_id: int | None = None
    dtk_last: dict[str, Any] = {}
    if dtk_cfg:
        from nothingup.kernel import distill

        dtk_reader = distill.TopKLogitReader(distill.resolve_topk_path(dtk_cfg["path"]))
        dtk_alpha = float(dtk_cfg.get("alpha", 0.5))
        dtk_temp = float(dtk_cfg.get("temperature", 1.0))
        dtk_kl_mode = str(dtk_cfg.get("kl_mode") or "forward")
        dtk_jsd_beta = float(dtk_cfg.get("jsd_beta", 0.5))
        dtk_conf_gate = str(dtk_cfg.get("confidence_gate") or "none")
        dtk_base_replay_kd_mode = str(dtk_cfg.get("base_replay_kd_mode") or "kd").lower()
        dtk_selective_kd_mode = str(dtk_cfg.get("selective_kd_mode") or "all").lower()
        dtk_skip_marker_seqs = _encode_kd_skip_markers(tok, dtk_cfg.get("kd_skip_markers"))
        dtk_remap_im_end = bool(dtk_cfg.get("remap_im_end_to_student_end", False))
        dtk_teacher_im_end_id = int(dtk_cfg.get("teacher_im_end_id") or 100265)
        dtk_student_end_id = distill._tok_id(tok, "<end>") if dtk_remap_im_end else None
        log(
            f"offline top-K logit distillation: {dtk_cfg['path']} (teacher={dtk_reader.meta.get('teacher')}, "
            f"K={dtk_reader.k}, alpha={dtk_alpha}, T={dtk_temp}, kl_mode={dtk_kl_mode}, "
            f"jsd_beta={dtk_jsd_beta}, confidence_gate={dtk_conf_gate}, "
            f"base_replay_kd_mode={dtk_base_replay_kd_mode}, selective_kd_mode={dtk_selective_kd_mode}, "
            f"skip_markers={len(dtk_skip_marker_seqs)}, remap_im_end={dtk_remap_im_end}"
            + (
                f"({dtk_teacher_im_end_id}->{dtk_student_end_id})"
                if dtk_remap_im_end and dtk_student_end_id is not None
                else ""
            )
            + ")"
        )
    elif dtk_online_cfg:
        from nothingup.kernel import distill

        dtk_alpha = float(dtk_online_cfg.get("alpha", 0.5))
        raw_alpha_end = dtk_online_cfg.get("alpha_end")
        dtk_alpha_end = float(raw_alpha_end) if raw_alpha_end is not None else None
        dtk_anneal_end_frac = float(dtk_online_cfg.get("anneal_end_frac", 1.0))
        dtk_temp = float(dtk_online_cfg.get("temperature", 1.0))
        dtk_kl_mode = str(dtk_online_cfg.get("kl_mode") or "jsd")
        dtk_jsd_beta = float(dtk_online_cfg.get("jsd_beta", 0.5))
        dtk_conf_gate = str(dtk_online_cfg.get("confidence_gate") or "none")
        dtk_base_replay_kd_mode = str(dtk_online_cfg.get("base_replay_kd_mode") or "kd").lower()
        dtk_selective_kd_mode = str(dtk_online_cfg.get("selective_kd_mode") or "all").lower()
        dtk_skip_marker_seqs = _encode_kd_skip_markers(tok, dtk_online_cfg.get("kd_skip_markers"))
        dtk_remap_im_end = bool(dtk_online_cfg.get("remap_im_end_to_student_end", False))
        dtk_teacher_im_end_id = int(dtk_online_cfg.get("teacher_im_end_id") or 100265)
        tok_eos = getattr(tok, "eos_id", None)
        online_teacher = distill.OnlineHFTeacher(
            str(dtk_online_cfg["teacher_model"]),
            device=dev,
            k=int(dtk_online_cfg.get("k", 64)),
            dtype=str(dtk_online_cfg.get("dtype") or "bf16"),
            chunk_tokens=dtk_online_cfg.get("chunk_tokens"),
            temperature=dtk_temp,
            eos_id=int(tok_eos) if tok_eos is not None else None,
            teacher_vocab=dtk_online_cfg.get("teacher_vocab"),
            student_vocab=int(tok.vocab_size),
            attn_implementation=dtk_online_cfg.get("attn_implementation"),
            use_compile=bool(dtk_online_cfg.get("use_compile", False)),
            student_tokenizer=tok,
            remap_im_end_to_student_end=dtk_remap_im_end,
            teacher_im_end_id=dtk_teacher_im_end_id,
        )
        log(
            f"online HF top-K logit distillation: {dtk_online_cfg['teacher_model']} "
            f"(K={online_teacher.k}, dtype={online_teacher.dtype_name}, alpha={dtk_alpha}"
            + (f"->{dtk_alpha_end}@{dtk_anneal_end_frac}" if dtk_alpha_end is not None else "")
            + f", T={dtk_temp}, kl_mode={dtk_kl_mode}, jsd_beta={dtk_jsd_beta}, "
            f"confidence_gate={dtk_conf_gate}, base_replay_kd_mode={dtk_base_replay_kd_mode}, "
            f"selective_kd_mode={dtk_selective_kd_mode}, skip_markers={len(dtk_skip_marker_seqs)}, "
            f"remap_im_end={online_teacher.remap_im_end_to_student_end}"
            + (
                f"({online_teacher.teacher_im_end_id}->{online_teacher.student_end_id})"
                if online_teacher.remap_im_end_to_student_end and online_teacher.student_end_id is not None
                else ""
            )
            + f", teacher_vocab={online_teacher.teacher_vocab})"
        )

    loss_mask_mode = o.get("loss_mask")
    has_phases = bool(spec.get("phases"))
    from nothingup.kernel import curriculum as curriculum_mod

    # what the curriculum was built from, for the receipt: a phase may change the stream's batch later
    curriculum_inputs = (int(total), int(stream.tokens_per_step))

    curriculum_ctrl = (
        curriculum_mod.CurriculumController.from_spec(spec, total_steps=total, tokens_per_step=stream.tokens_per_step)
        if has_phases
        else None
    )
    # A phase's `until_tokens` bounds the voyage, not only its schedule window (1 December: the hull screen's
    # 2.5B cap was declared in the spec, the phase was compiled, and the loop still trained the whole 11.38B diet).
    # Resolved BEFORE `ema_start_step`, `qat_start_step`, and `plateau_step` so start fractions use the bounded total!
    if curriculum_ctrl is not None and curriculum_ctrl.phases:
        last_end = int(curriculum_ctrl.phases[-1].end_step)
        if 0 < last_end < total:
            total = last_end
            log(f"curriculum phases cap voyage to {total} steps ({total * stream.tokens_per_step:,} tokens)")
            qat_start_step = (
                int(total * float(qat_cfg.get("start_frac", 0.9)))
                if isinstance(qat_cfg, dict)
                else (int(total * 0.9) if qat_cfg else total + 1)
            )
    boundary_steps = curriculum_ctrl.boundary_steps() if curriculum_ctrl is not None else frozenset()
    any_phase_assistant_mask = bool(
        loss_mask_mode == "assistant"
        or (curriculum_ctrl is not None and any(p.loss_mask == "assistant" for p in curriculum_ctrl.phases))
    )
    span_ids = packing.assistant_span_ids(tok) if loss_mask_mode == "assistant" else None
    need_selective_kd = bool(
        dtk_base_replay_kd_mode == "ce_only"
        or dtk_selective_kd_mode == "reasoning_pillar_only"
        or dtk_skip_marker_seqs
    )
    phase_span_ids = (
        packing.assistant_span_ids(tok)
        if (any_phase_assistant_mask or need_selective_kd)
        else None
    )
    tok_eos_id = getattr(tok, "eos_id", None)
    if tok_eos_id is not None:
        for _sdict in (span_ids, phase_span_ids):
            if _sdict is not None:
                _sdict.setdefault("eos_ids", set()).add(int(tok_eos_id))

    ema_cfg = o.get("ema")
    ema_weights: dict[str, torch.Tensor] | None = None
    ema_decay = 0.999
    ema_start_step = total + 1
    ema_every = 1
    ema_updates = 0
    _total_params_est = int(counts.get("total") or 0)
    ema_on_cpu = exec_profile.ema_device == "cpu"
    ema_cpu_runner: execution_mod.AsyncCpuEma | None = None
    from nothingup.kernel.async_ckpt import AsyncCheckpointWriter

    async_save_enabled = bool((spec.get("checkpoint") or {}).get("async_save", True)) and zero1_opt is None
    async_ckpt_writer: AsyncCheckpointWriter | None = (
        AsyncCheckpointWriter() if (async_save_enabled and dist_ctx.is_main) else None
    )
    if ema_cfg:
        if isinstance(ema_cfg, (int, float)):
            ema_decay = float(ema_cfg)
            ema_start_step = 0
            if _total_params_est > 50_000_000:
                ema_every = 10
        else:
            ema_decay = float(ema_cfg.get("decay", 0.999))
            ema_start_step = int(total * float(ema_cfg.get("start_frac", 0.8)))
            if "every_steps" in ema_cfg and ema_cfg["every_steps"] is not None:
                ema_every = max(1, int(ema_cfg["every_steps"]))
            elif _total_params_est > 50_000_000:
                ema_every = 10
            if "device" in ema_cfg and ema_cfg["device"] is not None:
                ema_on_cpu = str(ema_cfg["device"]).lower() == "cpu"
        ema_dev = torch.device("cpu") if ema_on_cpu else dev
        if ckpt is not None and (ckpt / "ema.safetensors").exists():
            ema_weights = {
                k: (
                    torch.from_numpy(v.astype(np.float32)).pin_memory()
                    if (ema_on_cpu and dev.type == "cuda")
                    else torch.from_numpy(v.astype(np.float32)).to(ema_dev)
                )
                for k, v in load_flat(ckpt / "ema.safetensors").items()
                if k in master
            }
            ema_updates = int(resumed_state.get("ema_updates", 0))
            log(f"resumed EMA shadow weights ({ema_updates} updates, decay={ema_decay}, device={ema_dev.type})")
        else:
            log(
                f"EMA weights enabled: decay={ema_decay}, start_step={ema_start_step}/{total}, "
                f"every={ema_every}, device={ema_dev.type}"
            )
        if ema_on_cpu:
            ema_cpu_runner = execution_mod.AsyncCpuEma(dev, initial_weights=ema_weights)

    # Resolve optional StructuredDecisionLoss slots (`optim.decision_loss`, e.g. `<rate>` -> `<G>..<RC>`)
    dl_cfg = o.get("decision_loss")
    if hasattr(dl_cfg, "to_raw_dict"):
        dl_cfg = dl_cfg.to_raw_dict()
    dl_weight = float(dl_cfg.get("weight", 1.0)) if isinstance(dl_cfg, dict) else 0.0
    decision_slots: list[dict[str, Any]] = []
    decision_last: dict[str, torch.Tensor] = {}
    if isinstance(dl_cfg, dict) and dl_weight > 0.0:
        for slot in dl_cfg.get("slots") or []:
            s_dict = slot.to_raw_dict() if hasattr(slot, "to_raw_dict") else dict(slot)
            trig_ids = list(tok.encode(str(s_dict["trigger_token"])))
            cls_ids = [list(tok.encode(str(c)))[-1] for c in (s_dict.get("classes") or []) if list(tok.encode(str(c)))]
            if trig_ids and len(cls_ids) >= 2:
                decision_slots.append(
                    {
                        "trigger_id": int(trig_ids[-1]),
                        "class_ids": cls_ids,
                        "ordered": bool(s_dict.get("ordered", True)),
                        "emd_weight": float(s_dict.get("emd_weight", 0.25)),
                        "label_smoothing": float(s_dict.get("label_smoothing", 0.02)),
                        "class_weights": s_dict.get("class_weights"),
                    }
                )
        if decision_slots:
            log(f"StructuredDecisionLoss enabled: {len(decision_slots)} slot(s), weight={dl_weight}")

    doc_eos_id = int(tok.eos_id) if getattr(raw_model, "doc_mask", False) else None
    mtp_depth = int(getattr(raw_model, "mtp", 0) or 0)
    mtp_weight = float(o.get("mtp_weight", 0.3)) if mtp_depth > 0 else 0.0
    mtp_token_frac = float(o.get("mtp_token_frac", 1.0)) if o.get("mtp_token_frac") is not None else 1.0
    mtp_last: dict[str, torch.Tensor] = {}
    if mtp_depth > 0 and mtp_weight > 0:
        log(
            f"Multi-Token Prediction (MTP): depth={mtp_depth}, weight={mtp_weight}, "
            f"token_frac={mtp_token_frac:g} (zero inference params)"
        )
    if curriculum_ctrl is not None and curriculum_ctrl.phases and any(p.save_plateau for p in curriculum_ctrl.phases):
        plateau_step = next(p.end_step for p in curriculum_ctrl.phases if p.save_plateau)
    elif curriculum_ctrl is not None and len(curriculum_ctrl.phases) > 1 and any(
        p.schedule in ("wsd", "wsd-slope") for p in curriculum_ctrl.phases
    ):
        plateau_step = next(p.end_step for p in curriculum_ctrl.phases if p.schedule in ("wsd", "wsd-slope"))
    else:
        plateau_step = (
            train_common.wsd_plateau_step(total, o)
            if spec.get("checkpoint", {}).get("save_plateau", o.get("schedule") in ("wsd", "wsd-slope"))
            else None
        )
    stretch_cfg = train_common.stretch_schedule(spec, total)
    stretch_applied = False

    sc = o.get("scaffold")
    if sc and not (sc.get("heads") or sc.get("riddles")):
        log("scaffold skipped: the scaffold names no heads or riddles")
        sc = None
    al = o.get("align")
    aligner = None
    if al:
        from nothingup.kernel import align as align_mod

        aligner = align_mod.Aligner(al, raw_model.cfg.layers, raw_model.cfg.heads, seed=spec["seed"], log=log)
        log(f"attention alignment to {aligner.maps.meta['teacher']} ({al['maps']}): "
            + ", ".join(f"{li}.{hi}<-{k}" for (li, hi), k in zip(aligner.slots, aligner.keys, strict=True))
            + f"; {aligner.windows} windows a step; weight {al.get('weight', 1.0)} to {al.get('hold', 0)}, "
            f"faded by {al.get('fade')}")  # fmt: skip
    # the pull adjusted as the voyage learns (21 November, thorp/align_adapt.py): `fixed` (no adapt block) is the
    # schedule as written, the same arithmetic as before
    adapt = None
    if aligner is not None:
        adapt = align_adapt.Adapt(al, aligner.slots, total, dev, T.scaffold_weight, log=log)
        adapt.load(resumed_state.get("align_adapt"))
        if adapt.method != "fixed":
            log(f"the pull adapts: {adapt.method} ({al.get('adapt')})")
    head_last: dict = {}  # the last step's per-head distances, for the log
    # what the scaffold needs before the first step; `probing` is the probe phase: the pull pulsed down, each pinned
    # head's distance logged every step
    picks, flags, sample, riddle_cfg, pools, probing = train_common.scaffold_setup(
        sc, tok, m["context"], model, log, lambda: metre_flags(tok, list(prep.recipe), dev)
    )

    staged = train_common.scaffold_staged(sc, riddle_cfg)
    if dist_ctx.is_distributed:
        # Plain CE, z-loss, data.megashards (deterministic per-rank slices), optim.distill_topk (rank-aligned
        # slices), and optim.loss_mask (token-count-weighted gradient all-reduce) all match single-GPU exactly.
        uneven = [n for n, on in (("a scaffold's pinned heads", picks), ("a teacher", teacher is not None),
                                  ("riddles", riddle_cfg), ("an attention alignment", aligner is not None),
                                  ("optim.copy_weight", cw and cw.get("alpha"))) if on]  # fmt: skip
        if uneven:
            raise UnsupportedSpec(f"{', '.join(uneven)} on several cards: not proven equal to one card; sail it on one")
    zero = torch.zeros((), device=dev)
    # NOTHINGUP_TORCH_COMPILE=1 compiles the plain forward pass (the scaffold's own passes stay eager).
    # NOTHINGUP_TORCH_COMPILE_STEP=1 also compiles the loss, so the forward and the cross-entropy become one graph;
    # NOTHINGUP_TORCH_COMPILE_MODE selects torch.compile's mode ("max-autotune" for a long CUDA run, "reduce-overhead"
    # for the launch-bound 21m). Both are opt-in: a compiled graph is a different kernel order and must be checked
    # against the eager loss before a voyage is trusted with it.
    compile_env = os.environ.get("NOTHINGUP_TORCH_COMPILE")
    want_compile = (compile_env == "1") if compile_env is not None else (dev.type == "cuda")
    compile_mode = exec_profile.compile_mode
    from nothingup.kernel import compile_cache

    if want_compile:
        # Block AttnRes & hybrid MoE layers specialize per block-count/mixer kind (>8 default slots);
        # raise cache_size_limit so late layers never fall back to eager execution.
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 64)
        compile_cache.load(log)  # the last box's compiled graphs for this class and shape (NOTHINGUP_COMPILE_CACHE, 26 November)
    # NOTHINGUP_GRAD_OVERLAP=1 (or execution.grad_overlap="on") on several cards: split the compiled forward into one
    # graph a block so GradOverlap can send a block's gradients while the block below is still in backward.
    # NOTHINGUP_COMPILE_BLOCKS=0 keeps the one whole graph: fusion across blocks, no overlap inside backward.
    cut_blocks = grad_overlap_on and want_compile and distributed.compile_blocks_wanted()
    if cut_blocks:
        cast(Any, raw_model).break_between_blocks = True
    fwd = torch.compile(model, mode=compile_mode) if want_compile else model
    # Liger's fused linear-cross-entropy for the head and the MTP heads (NOTHINGUP_LIGER=1 on CUDA, thorp/liger.py, 27
    # November): supports assistant-masked SFT natively via `ignore_index=-100`.
    from nothingup.kernel import liger

    liger_on = liger.flce(dev.type) is not None
    if liger.wanted() and not liger_on:
        log("NOTHINGUP_LIGER=1 but Liger's fused cross-entropy is not used here (not CUDA or not installed): "
            "the chunked cross-entropy runs")  # fmt: skip
    elif liger_on:
        log("Liger fused linear-cross-entropy for the head (NOTHINGUP_LIGER): each window's loss is logged as the step's mean")
    fused_head_fn = (
        torch.compile(fused_linear_ce_zloss, mode=compile_mode)
        if want_compile and not liger_on
        else fused_linear_ce_zloss
    )
    mtp_fn = (
        torch.compile(raw_model.mtp_loss, mode=compile_mode)
        if (want_compile and not liger_on and mtp_depth > 0 and hasattr(raw_model, "mtp_loss"))
        else (raw_model.mtp_loss if hasattr(raw_model, "mtp_loss") else None)
    )
    use_fused_head = (
        not (picks or teacher is not None or dtk_reader is not None or online_teacher is not None or (cw and cw.get("alpha")) or riddle_cfg or aligner is not None)
        and hasattr(raw_model, "forward_hidden")
        and hasattr(raw_model, "output_weight")
    )

    aux_last: list[torch.Tensor] = []  # each forward's extra loss terms since loss_fn began (has_aux)

    cursor = StepCursor(
        step=start,
        tokens_seen=tokens_seen,
        stretch_applied=stretch_applied,
        qat_enabled=qat_enabled,
        fp8_active=bool(o.get("fp8")),
        fp8_recipe=init_fp8_recipe,
        ema_updates=ema_updates,
        ema_weights=ema_weights,
        mtp_weight=mtp_weight,
        mtp_token_frac=mtp_token_frac,
        active_phase_loss_mask=loss_mask_mode,
        base_o_pass=o_pass,
        active_o_pass=o_pass,
        fwd=fwd,
        aux_last=aux_last,
        mtp_last=mtp_last,
        dtk_last=dtk_last,
        decision_last=decision_last,
        head_last=head_last,
    )

    def _call_fwd(x_in, *, return_hidden: bool = False, apply_embed_down: bool = True, doc_meta=None):
        from nothingup.kernel.train_helpers import call_model_forward

        return call_model_forward(
            cursor.fwd,
            x_in,
            has_aux=has_aux,
            aux_sink=cursor.aux_last,
            doc_eos_id=doc_eos_id,
            want_compile=want_compile,
            return_hidden=return_hidden,
            apply_embed_down=apply_embed_down,
            doc_meta=doc_meta,
            mark_dynamic_fn=torch._dynamo.mark_dynamic,
        )

    # Phase 6.4: Rank-0-first torch.compile warmup at exact production micro-batch shape & full loss graph
    # (including doc_meta, fused_head_fn, and mtp_fn) before barrier so Ranks 1..7 hit a warm Inductor cache.
    if dist_ctx.is_distributed and want_compile and dev.type == "cuda":
        if dist_ctx.is_main:
            log("compile warmup: Rank 0 populating inductor cache at full micro-batch shape before barrier")
            w_ctx = int(m["context"])
            mr_warmup = max(1, min(rows_here, T.micro_rows(o_pass, w_ctx, rows_here)))
            dummy_x = torch.zeros((mr_warmup, w_ctx), dtype=torch.long, device=dev)
            dummy_y = torch.zeros((mr_warmup, w_ctx), dtype=torch.long, device=dev)
            w_doc_meta = None
            if doc_eos_id is not None:
                cu_s = torch.arange(0, (mr_warmup + 1) * w_ctx, w_ctx, dtype=torch.int32, device=dev)
                d_ids = torch.zeros((mr_warmup, w_ctx), dtype=torch.int32, device=dev)
                p_ids = torch.arange(w_ctx, dtype=torch.long, device=dev).unsqueeze(0).expand(mr_warmup, w_ctx).contiguous()
                w_doc_meta = (cu_s, w_ctx, d_ids, p_ids)
            w_z = float(o.get("z_loss") or 0.0)
            w_scale = raw_model.logits_scale() if hasattr(raw_model, "logits_scale") else 1.0
            with torch.enable_grad():
                if use_fused_head:
                    h_w = _call_fwd(dummy_x, return_hidden=True, doc_meta=w_doc_meta)
                    w_loss, _ = fused_head_fn(h_w, raw_model.output_weight(), dummy_y, z_loss=w_z, scale=w_scale, need_per_window=False)
                    if mtp_depth > 0 and mtp_weight > 0 and mtp_fn is not None:
                        w_loss = w_loss + mtp_weight * mtp_fn(h_w, dummy_y, token_frac=mtp_token_frac, step_offset=0)
                else:
                    logits_w = _call_fwd(dummy_x, return_hidden=False, doc_meta=w_doc_meta)
                    w_loss = F.cross_entropy(logits_w.float().reshape(-1, logits_w.shape[-1]), dummy_y.reshape(-1))
                w_loss.backward()
            aux_last.clear()
            for p in raw_model.parameters():
                p.grad = None
            torch.cuda.synchronize(dev)
        distributed.barrier(dist_ctx)

    z_weight = float(o.get("z_loss") or 0.0)

    def _lr_for(at: int) -> float:
        return train_common.scheduled_lr(o, curriculum_ctrl, at, total)

    def _loss_core(x, y, sw: float, hw, rb: dict, on, pull: bool = True, split: bool = False, lmask=None, tk=None, doc_meta=None):
        dist = []
        long = x.shape[1] > int(m["context"]) or not pull
        z = z_weight
        use_kd = (
            (tk is not None or online_teacher is not None)
            and hasattr(raw_model, "forward_hidden")
            and hasattr(raw_model, "output_weight")
        )
        cur_dtk_alpha = dtk_alpha
        kd_bypassed_to_ce = False
        if use_kd and dtk_alpha_end is not None:
            from nothingup.kernel import distill as _distill

            cur_dtk_alpha = _distill.effective_distill_alpha(
                cursor.step, total, dtk_alpha, dtk_alpha_end, dtk_anneal_end_frac
            )
            if tk is None and online_teacher is not None and cur_dtk_alpha <= 1e-6:
                dtk_last.pop("ce_t", None)
                dtk_last.pop("kl_t", None)
                use_kd = False
                kd_bypassed_to_ce = True
        if use_kd:
            from nothingup.kernel import distill as _distill

            kl_mask_t = None
            teacher_scaled = False
            if tk is None and online_teacher is not None:
                tk = online_teacher.topk_for_batch(x)
                kl_mask_t = _distill.valid_teacher_token_mask(x, y, online_teacher.teacher_vocab)
                teacher_scaled = True
            elif tk is not None and dtk_remap_im_end and dtk_student_end_id is not None:
                tk = _distill.remap_teacher_stop_topk(
                    tk[0],
                    tk[1],
                    teacher_im_end_id=dtk_teacher_im_end_id,
                    student_end_id=dtk_student_end_id,
                )
            if dtk_base_replay_kd_mode == "ce_only" or dtk_skip_marker_seqs:
                sel_km = _build_selective_kd_mask(
                    x,
                    y,
                    phase_span_ids,
                    ce_only_base_replay=(dtk_base_replay_kd_mode == "ce_only"),
                    skip_marker_token_seqs=dtk_skip_marker_seqs,
                )
                if sel_km is not None:
                    kl_mask_t = sel_km if kl_mask_t is None else (kl_mask_t * sel_km)
            assert tk is not None

            need_pre_down = bool(
                mtp_depth > 0 and cursor.mtp_weight > 0 and mtp_fn is not None and getattr(raw_model, "factorised", False)
            )
            h_width = _call_fwd(
                x, return_hidden=True, doc_meta=doc_meta, apply_embed_down=not need_pre_down
            )
            h = raw_model.embed_down(h_width) if need_pre_down else h_width
            scale = raw_model.logits_scale() if hasattr(raw_model, "logits_scale") else 1.0
            base, ce_m, kl_m = _distill.chunked_topk_kl_ce_loss(
                h,
                raw_model.output_weight(),
                y,
                tk[0],
                tk[1],
                alpha=cur_dtk_alpha,
                temperature=dtk_temp,
                scale=scale,
                loss_mask=lmask,
                kl_mask=kl_mask_t,
                confidence_gate=dtk_conf_gate,
                teacher_scaled=teacher_scaled,
                kl_mode=dtk_kl_mode,
                jsd_beta=dtk_jsd_beta,
                z_loss=z,
                checkpoint_chunks=True,
            )
            # Store tensors (no per-microbatch .item() host sync); flushed via packed_t at sync steps.
            dtk_last["ce_t"] = ce_m.detach()
            dtk_last["kl_t"] = kl_m.detach()
            if mtp_depth > 0 and cursor.mtp_weight > 0 and mtp_fn is not None:
                ml = mtp_fn(
                    h_width,
                    y,
                    loss_mask=lmask,
                    token_frac=cursor.mtp_token_frac,
                    step_offset=cursor.step,
                )
                cursor.mtp_last["t"] = ml.detach()
                base = base + cursor.mtp_weight * ml
            if decision_slots:
                dl_tot = zero
                dl_ce_sum = zero
                dl_emd_sum = zero
                dl_trig_sum = zero
                w_out_dl = raw_model.output_weight()
                for dslot in decision_slots:
                    sl_loss, sl_st = structured_decision_loss(
                        h,
                        w_out_dl,
                        x,
                        y,
                        trigger_id=dslot["trigger_id"],
                        class_ids=dslot["class_ids"],
                        ordered=dslot["ordered"],
                        emd_weight=dslot["emd_weight"],
                        label_smoothing=dslot["label_smoothing"],
                        class_weights=dslot["class_weights"],
                        scale=scale,
                        sync_stats=False,
                    )
                    dl_tot = dl_tot + sl_loss
                    dl_ce_sum = dl_ce_sum + cast(torch.Tensor, sl_st["ce"])
                    dl_emd_sum = dl_emd_sum + cast(torch.Tensor, sl_st["emd"])
                    dl_trig_sum = dl_trig_sum + cast(torch.Tensor, sl_st["n_triggers"])
                base = base + dl_weight * dl_tot
                decision_last["ce"] = dl_ce_sum / len(decision_slots)
                decision_last["emd"] = dl_emd_sum / len(decision_slots)
                decision_last["n_triggers"] = dl_trig_sum
            per_window = ce_m.expand(x.shape[0])
            parts = [zero, zero, zero]
            return base, per_window, torch.stack([p.float() for p in parts])
        if (
            use_fused_head
            or (kd_bypassed_to_ce and hasattr(raw_model, "forward_hidden") and hasattr(raw_model, "output_weight"))
        ) and (
            os.environ.get("NOTHINGUP_FUSED_HEAD", "1") != "0"
            or long
            or (mtp_depth > 0 and cursor.mtp_weight > 0)
            or bool(decision_slots)
        ):
            # Zero-materialization Linear-CE + z-loss (+ optional MTP & StructuredDecisionLoss!)
            need_pre_down = bool(
                mtp_depth > 0 and cursor.mtp_weight > 0 and mtp_fn is not None and getattr(raw_model, "factorised", False)
            )
            h_width = _call_fwd(
                x, return_hidden=True, doc_meta=doc_meta, apply_embed_down=not need_pre_down
            )
            h = raw_model.embed_down(h_width) if need_pre_down else h_width
            scale = raw_model.logits_scale() if hasattr(raw_model, "logits_scale") else 1.0
            base, per_window = fused_head_fn(
                h, raw_model.output_weight(), y, z_loss=z, scale=scale, loss_mask=lmask,
                **({"need_per_window": False} if liger_on else {}),
            )
            if mtp_depth > 0 and cursor.mtp_weight > 0 and mtp_fn is not None:
                ml = mtp_fn(
                    h_width,
                    y,
                    loss_mask=lmask,
                    token_frac=cursor.mtp_token_frac,
                    step_offset=cursor.step,
                )
                cursor.mtp_last["t"] = ml.detach()
                base = base + cursor.mtp_weight * ml
            if decision_slots:
                dl_tot = zero
                dl_ce_sum = zero
                dl_emd_sum = zero
                dl_trig_sum = zero
                w_out_dl = raw_model.output_weight()
                for dslot in decision_slots:
                    sl_loss, sl_st = structured_decision_loss(
                        h,
                        w_out_dl,
                        x,
                        y,
                        trigger_id=dslot["trigger_id"],
                        class_ids=dslot["class_ids"],
                        ordered=dslot["ordered"],
                        emd_weight=dslot["emd_weight"],
                        label_smoothing=dslot["label_smoothing"],
                        class_weights=dslot["class_weights"],
                        scale=scale,
                        sync_stats=False,
                    )
                    dl_tot = dl_tot + sl_loss
                    dl_ce_sum = dl_ce_sum + cast(torch.Tensor, sl_st["ce"])
                    dl_emd_sum = dl_emd_sum + cast(torch.Tensor, sl_st["emd"])
                    dl_trig_sum = dl_trig_sum + cast(torch.Tensor, sl_st["n_triggers"])
                base = base + dl_weight * dl_tot
                decision_last["ce"] = dl_ce_sum / len(decision_slots)
                decision_last["emd"] = dl_emd_sum / len(decision_slots)
                decision_last["n_triggers"] = dl_trig_sum
            parts = [zero, zero, zero]
            return base, per_window, torch.stack([p.float() for p in parts])
        if picks and sc is not None and not sample and not long:
            logits, pats = raw_model.forward_attending(x, picks)
            dist = scaffold_head_losses(pats, x, sc, teacher_targets(teacher, x, sc), flags)
            sl = scaffold_loss(pats, x, sc, on=on if staged else None, weights=hw, per_head=dist)
        elif picks and sc is not None and not long:
            logits = _call_fwd(x, doc_meta=doc_meta)
            xs = x[: int(sample["windows"]), : int(sample["length"])]
            _, pats = raw_model.forward_attending(xs, picks)
            dist = scaffold_head_losses(pats, xs, sc, teacher_targets(teacher, xs, sc), flags)
            sl = scaffold_loss(pats, xs, sc, on=on if staged else None, weights=hw, per_head=dist)
        else:
            logits = _call_fwd(x, doc_meta=doc_meta)
            sl = zero
        riddle = riddle_losses(raw_model, rb, riddle_cfg) if riddle_cfg and pull else [zero, zero]
        if staged:
            riddle = [riddle[0] * on[-2], riddle[1] * on[-1]]
        parts = [sl] + riddle
        aterm = None
        if aligner is not None and adapt is not None and rb.get("align") is not None:
            at, aidx, aw, awt = rb["align"]
            _, apats = raw_model.forward_attending(at, aligner.picks)
            hl = align_head_losses(apats, aligner.slots, aidx, aw)
            aloss = hl.mean()
            head_last["v"] = hl.detach()
            aterm = aloss if split else adapt.term(hl, awt, rb["align_env"])
            parts = parts + [aloss]
        ce = ce_chunked(logits, y)
        if lmask is not None:
            lm = lmask.to(ce.dtype)
            per_window = (ce * lm).sum(dim=1) / torch.clamp(lm.sum(dim=1), min=1.0)
            ce_mean = (ce * lm).sum() / torch.clamp(lm.sum(), min=1.0)
        else:
            per_window = ce.mean(dim=1)
            ce_mean = per_window.mean()
        if teacher is not None and float(teach.get("alpha", 0.5)) > 0:
            Tt, a = float(teach.get("temperature", 1.0)), float(teach.get("alpha", 0.5))
            with torch.no_grad():
                t_lp = torch.log_softmax(teacher(x).float() / Tt, dim=-1)
            s_lp = torch.log_softmax(logits.float() / Tt, dim=-1)
            kl = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).mean()
            base = (1 - a) * ce_mean + a * Tt * Tt * kl
        elif not cw or not cw.get("alpha"):
            base = ce_mean
        else:
            base = copy_weighted(ce, x, y, cw, markers)
        pull_term = parts[0] + sw * (parts[1] + parts[2]) if riddle_cfg else parts[0]
        if aterm is not None and not split:
            pull_term = pull_term + aterm
        if probing:
            parts = parts + [d.detach() for d in dist]
        if z > 0:
            lse = torch.logsumexp(logits, dim=-1)
            base = base + z * lse.float().pow(2).mean()
        if split:
            return base + pull_term, (aterm if aterm is not None else zero), per_window, torch.stack([p.float() for p in parts])
        return base + pull_term, per_window, torch.stack([p.float() for p in parts])

    def loss_fn(*a, **kw):
        """`_loss_core`, with the loss terms the blocks add themselves (has_aux: a mixture of experts' balancing loss)
        added to the step's loss, so the micro-batch weighting and the cards' averaging treat them as the rest of it."""
        if not has_aux:
            return _loss_core(*a, **kw)
        aux_last.clear()
        out = _loss_core(*a, **kw)
        if aux_last:
            extra = torch.stack([t.float() for t in aux_last]).sum()
            aux_last.clear()
            out = (out[0] + extra, *out[1:])
        return out

    want_compile_step = bool(exec_profile.compile_step or os.environ.get("NOTHINGUP_TORCH_COMPILE_STEP") == "1")
    if want_compile_step:
        # Compile the full forward + loss graph (including MTP/aux losses when explicitly enabled).
        # Skip only when dynamic Python-side schedules (picks, teacher, distill_topk, riddles, aligner) run.
        if not (picks or teacher is not None or dtk_reader is not None or online_teacher is not None or riddle_cfg or aligner is not None):
            loss_fn = torch.compile(loss_fn, mode=compile_mode)

    def riddle_batch(step: int) -> dict:
        return riddle_batch_torch(riddle_cfg, pools, step, dev)

    groups = raw_model.param_groups()
    sieves = train_common.Sieves(
        groups,
        sieves_init_master if sieves_init_master is not None else master,
        start,
        lambda t: float(t.sum()),
        keep=sieves_keep_cpu,
    )
    del sieves_init_master
    books = train_common.BookLoss()  # the loss per book since the last record
    offline = list(T.offline_evaluators(spec))
    _GENERATIVE_EVALUATORS = frozenset(
        {"browser_tools", "bfcl", "when2call", "ontology_v2", "niah", "ratings", "au_talk", "ifeval"}
    )
    deferred_gen_evals: list[str] = []
    if exec_profile.defer_generative_evals:
        ev_cfg = spec.get("eval") or {}
        configured_evals = list(ev_cfg.get("evaluators") or [])
        deferred_gen_evals = [e for e in configured_evals if e in _GENERATIVE_EVALUATORS]
        if deferred_gen_evals:
            offline = sorted(set(offline) | set(deferred_gen_evals))
            log(f"execution.defer_generative_evals=True: deferring {deferred_gen_evals} to off-box AsyncCheckpointScorer")
    async_scorer: Any = None
    if deferred_gen_evals and dist_ctx.is_main:
        _as_fn = protocols.get_hook("async_score_mod")
        if _as_fn is not None:
            async_scorer = _as_fn().AsyncCheckpointScorer()
    stop = T.stop_flag()
    cast(Any, stop).log = log
    from nothingup.kernel import milestones as milestones_mod

    ms = milestones_mod.declared(spec, total)
    judged_milestones: set[int] = milestones_mod.judged_in(ms, rid, rec) if ms and start and dist_ctx.is_main else set()
    params = dict(raw_model.named_parameters())
    overlap = distributed.GradOverlap(cast(dict[str, torch.Tensor], params), dist_ctx) if grad_overlap_on else None
    if overlap is not None:
        log(f"gradients sent while backward runs: {len(overlap.buckets)} buckets of up to {distributed.BUCKET_MB:.0f} MB, "
            f"{'bf16' if overlap.wire != torch.float32 else 'float32'} (NOTHINGUP_GRAD_OVERLAP)"
            f"{'; one compiled graph a block' if cut_blocks else ''}")
    from nothingup.kernel import step_profile

    # where a step's time goes (spec `profile` or NOTHINGUP_PROFILE, 26 November): the main card only, a label
    profiler = step_profile.StepProfile(spec, rid, start, dev, log) if dist_ctx.is_main else None
    n_params = int(counts.get("total") or sum(p.numel() for p in params.values()))

    empty_f32 = torch.empty(0, dtype=torch.float32, device=dev)
    one_f32 = torch.ones(1, dtype=torch.float32, device=dev)

    # NOTHINGUP_SYNC_EVERY=N (27 November): the step's scalars (the loss, the gradient's norm, each window's loss) are read
    # from the GPU every N steps rather than every step. Each read is a `.cpu()`, which waits for the GPU to finish all
    # it was given, so the CPU could not line up the next step behind the one running. The steps between are kept on
    # the GPU and read together at the next sync; a step that logs, evaluates, checkpoints, ends the voyage or may stop
    # it is always a sync step, so nothing is ever written from unread steps. What changes: a loss that is not finite
    # is found at the next sync, up to N-1 steps after the weights took it (no checkpoint is written between, so the
    # voyage resumes from a clean one), and on several cards a stop is heard at the next sync. Only the plain voyage
    # takes it: a scaffold, an alignment, a teacher, distillation or a copy weight read the GPU each step for their own
    # arithmetic (a loss mask no longer does: it is built on the CPU and given to the loss as ignore_index, 29 November).
    try:
        sync_asked = (
            max(1, int(os.environ["NOTHINGUP_SYNC_EVERY"]))
            if os.environ.get("NOTHINGUP_SYNC_EVERY")
            else exec_profile.sync_every
        )
    except ValueError:
        raise UnsupportedSpec(f"NOTHINGUP_SYNC_EVERY={os.environ.get('NOTHINGUP_SYNC_EVERY')!r}: a whole number of steps") from None
    plain_step = not (sc or aligner is not None or (cw and cw.get("alpha")) or teacher is not None)
    sync_every = sync_asked if plain_step else 1
    if sync_asked > 1:
        log(f"the step's scalars are read from the GPU every {sync_every} steps (NOTHINGUP_SYNC_EVERY)" if sync_every > 1 else
            "NOTHINGUP_SYNC_EVERY is not taken: this voyage's loss reads the GPU every step")  # fmt: skip
    every_eval = int(spec["eval"]["every_steps"])
    light_every = int((spec["eval"].get("light") or {}).get("every_steps") or 0)

    keep_every = int((spec.get("checkpoint") or {}).get("keep_every") or 0)

    def sync_step(n: int) -> bool:
        if n in boundary_steps or (keep_every and n % keep_every == 0):
            return True
        return is_sync_step(
            n, sync_every=sync_every, start=start, total=total, every_eval=every_eval,
            every_ckpt=train_common.checkpoint_every(spec), light_every=light_every, plateau_step=plateau_step,  # read live: `every_minutes` retunes it
            stop_after=stop_after, is_distributed=dist_ctx.is_distributed, has_signal=stop.signal is not None,
        )

    def drain_pending(current_t: torch.Tensor) -> tuple[list[dict], list[float]]:
        return drain_pending_steps(cursor.pending, current_t, books, cursor.step, sync_every)

    # NOTHINGUP_DEFER_ALL_EVALS=1 on several cards (27 November): the loop's readings before the last are left to
    # `thorp score` (an `eval_offline` artifact on the step's checkpoint or snapshot, as `eval.offline` leaves them),
    # so the other cards never wait at a collective while the main card evaluates. The last reading stays in the loop.
    # Nothing is judged in the loop meanwhile: a milestone that would recall the voyage is only read at home.
    defer_all_evals = dist_ctx.is_distributed and os.environ.get("NOTHINGUP_DEFER_ALL_EVALS", "0") == "1"
    if defer_all_evals:
        log("readings before the last are left to `thorp score` (NOTHINGUP_DEFER_ALL_EVALS): the cards never wait on one"
            + ("; this voyage's milestones are not judged in the loop" if ms else ""))  # fmt: skip
    pre_sharded = bool(
        ms_dir
        or getattr(stream, "pre_sharded", False)
        or isinstance(
            stream,
            (
                megashards.MegashardStream,
                megashards.MixedMegashardStream,
                megashards.RollingMegashardStream,
                megashards.MixedRollingMegashardStream,
            ),
        )
    )
    _bg_loss_mask_fn = (
        (lambda x_np, y_np: packing.assistant_loss_mask_vec(x_np, y_np, span_ids))
        if span_ids is not None
        else None
    )
    _bg_doc_eos = doc_eos_id if (doc_eos_id is not None and (not dist_ctx.is_distributed or pre_sharded)) else None
    _bg_micro_rows = T.micro_rows(o_pass, int(m["context"]), rows_here)

    use_flat_grad_buffer = (
        zero1_opt is None
        and overlap is None
        and not (adapt is not None and adapt.method in align_adapt.SPLIT)
        and (exec_profile.grad_buffer == "flat" or (exec_profile.grad_buffer == "auto" and dev.type == "cuda"))
    )
    grad_buffer: FlatGradBuffer | None = (
        FlatGradBuffer(cast(dict[str, torch.Tensor], params)) if use_flat_grad_buffer else None
    )
    if grad_buffer is not None:
        log(f"FlatGradBuffer enabled: {grad_buffer.flat.numel():,} contiguous FP32 elements")

    cg_eligible, cg_skip_reason = _cuda_graphs_eligible(
        cuda_graphs_mode=exec_profile.cuda_graphs,
        dev_type=dev.type,
        use_fused_head=use_fused_head,
        zero1_active=zero1_opt is not None,
        overlap_active=overlap is not None,
        has_aux_teacher_or_picks=bool(
            picks or teacher is not None or dtk_reader is not None or online_teacher is not None or riddle_cfg or aligner is not None
        ),
        split_adapt=bool(adapt is not None and adapt.method in align_adapt.SPLIT),
        has_grad_buffer=grad_buffer is not None,
        has_doc_mask=_bg_doc_eos is not None,
        model_spec=m,
    )
    static_cu_seqlens_len: int | None = None
    cuda_graph_runner: CudaGraphMicroStepRunner | None = None
    if cg_eligible:
        if _bg_doc_eos is not None:
            raw_md = (os.environ.get("NOTHINGUP_CUDA_GRAPH_MAX_DOCS") or "").strip()
            max_docs = int(raw_md) if (raw_md.isdigit() and int(raw_md) > 0) else max(128, _bg_micro_rows * 16)
            static_cu_seqlens_len = max_docs + 1
        if want_compile and compile_mode == "reduce-overhead":
            log(
                "note: cuda_graphs with compile_mode='reduce-overhead' nests Inductor cudagraphs; "
                "prefer compile_mode='max-autotune-no-cudagraphs'"
            )
        cuda_graph_runner = CudaGraphMicroStepRunner(
            warmup_steps=3,
            static_cu_seqlens_len=static_cu_seqlens_len,
        )
        log(
            f"CUDA graph micro-step runner enabled (mode={exec_profile.cuda_graphs}, "
            f"static_cu_seqlens_len={static_cu_seqlens_len})"
        )
    elif cg_skip_reason is not None:
        log(f"CUDA graphs requested ({exec_profile.cuda_graphs}) but skipped: {cg_skip_reason}")

    vctx = VoyageContext(
        spec=VoyageSpec(
            run_id=rid,
            spec=spec,
            total_steps=total,
            start_step=start,
            tokeniser_id=tok.id,
            precision=precision,
            exec_profile=exec_profile,
            every_eval=every_eval,
            light_every=light_every,
            keep_every=keep_every,
            sync_every=sync_every,
            defer_all_evals=defer_all_evals,
            offline=offline,
            deferred_gen_evals=deferred_gen_evals,
            plateau_step=plateau_step,
            boundary_steps=boundary_steps,
            z_weight=z_weight,
            mtp_depth=mtp_depth,
            has_state=has_state,
            has_aux=has_aux,
            pre_sharded=pre_sharded,
            legacy_resume=legacy_resume,
            want_compile=want_compile,
            compile_mode=compile_mode,
            ema_cfg=ema_cfg,
            ema_decay=ema_decay,
            ema_start_step=ema_start_step,
            ema_every=ema_every,
            qat_cfg=qat_cfg,
            qat_start_step=qat_start_step,
            stretch_cfg=stretch_cfg,
            seed=seed,
            inherit=inherit,
            ckpt=ckpt,
            curriculum_inputs=curriculum_inputs,
            n_params=n_params,
            loss_mask_mode=loss_mask_mode,
            sc=sc,
            riddle_cfg=riddle_cfg,
            staged=staged,
            probing=probing,
            teach=teach,
            cw=cw,
            dtk_alpha=dtk_alpha,
            dtk_alpha_end=dtk_alpha_end,
            dtk_anneal_end_frac=dtk_anneal_end_frac,
            dtk_temp=dtk_temp,
            dtk_kl_mode=dtk_kl_mode,
            dtk_jsd_beta=dtk_jsd_beta,
            dtk_conf_gate=dtk_conf_gate,
            dl_weight=dl_weight,
            decision_slots=decision_slots,
            doc_eos_id=doc_eos_id,
            bg_doc_eos=_bg_doc_eos,
            mup_scales=mup_scales,
            stop_after=stop_after,
            use_fused_head=use_fused_head,
            liger_on=liger_on,
            grad_clip=float(o["grad_clip"]),
            o_cfg=o,
            m_cfg=m,
            fp8_backend=exec_profile.fp8_backend,
            muon_ortho=exec_profile.muon_ortho,
            use_flat_grad_buffer=use_flat_grad_buffer,
            cuda_graphs_mode=exec_profile.cuda_graphs,
        ),
        resources=VoyageResources(
            raw_model=raw_model,
            master=master,
            params=params,
            opt=opt,
            muon=muon,
            muon_keys=muon_keys,
            stream=stream,
            prep=prep,
            dev=dev,
            dist_ctx=dist_ctx,
            cloud_store=cloud_store,
            ckpt_uploader=ckpt_uploader,
            async_ckpt_writer=async_ckpt_writer,
            async_scorer=async_scorer,
            ema_cpu_runner=ema_cpu_runner,
            zero1_opt=zero1_opt,
            curriculum_ctrl=curriculum_ctrl,
            aligner=aligner,
            adapt=adapt,
            teacher=teacher,
            dtk_reader=dtk_reader,
            online_teacher=online_teacher,
            markers=markers,
            overlap=overlap,
            profiler=profiler,
            sieves=sieves,
            books=books,
            buf=buf,
            rec=rec,
            log=log,
            run_state=run_state,
            stop=stop,
            span_ids=span_ids,
            phase_span_ids=phase_span_ids,
            bg_loss_mask_fn=_bg_loss_mask_fn,
            distributed_mod=distributed,
            packing_mod=packing,
            lr_fn=_lr_for,
            empty_f32=empty_f32,
            one_f32=one_f32,
            grad_buffer=grad_buffer,
            cuda_graph_runner=cuda_graph_runner,
        ),
        cursor=cursor,
    )

    def _write_receipt(at: int) -> None:
        write_training_receipt(vctx, at)

    def _switch_qat(cfg: Any, at: int) -> None:
        start_qat(raw_model, cfg, at, log)
        cursor.qat_enabled = True
        if cuda_graph_runner is not None:
            cuda_graph_runner.reset()
        if want_compile:
            # hooks added to a module torch.compile has already traced are ignored, even by a fresh compile,
            # until its cache is reset: QAT would look on and round nothing
            torch._dynamo.reset()
            cursor.fwd = torch.compile(raw_model, mode=compile_mode)

    def _apply_phase_setup(at_step: int) -> int:
        """Apply curriculum phase transition (context, mix_weights, FP8/BF16 toggle, MTP weight, QAT) on the main
        thread BEFORE launching a `PrefetchedLoader` segment, returning the segment's `micro_rows`."""
        cur_ctx = int(getattr(stream, "context", m["context"]))
        if curriculum_ctrl is not None:
            activated = curriculum_ctrl.apply_phase_transition(
                at_step,
                model=raw_model,
                stream=stream,
                allow_legacy_discard=legacy_resume or (start > 0 and train_common.launch_id_of(spec) is None),
            )
            if activated is not None:
                if cuda_graph_runner is not None:
                    cuda_graph_runner.reset()
                cur_ctx = int(activated.context)
                cursor.active_phase_loss_mask = activated.loss_mask
                if mtp_depth > 0:  # a phase's own, else the spec's: the same on a resume as straight through
                    own = activated.mtp_weight
                    cursor.mtp_weight = float(own if own is not None else o.get("mtp_weight", 0.3))
                    own_tf = activated.mtp_token_frac
                    raw_tf = own_tf if own_tf is not None else o.get("mtp_token_frac", 1.0)
                    cursor.mtp_token_frac = float(raw_tf if raw_tf is not None else 1.0)
                # Live per-phase FP8 <-> BF16 toggle (`fp8: "auto"/true` in Stage 1 -> `fp8: false` in cooldown)
                want_fp8 = activated.fp8
                if want_fp8 and not cursor.fp8_active:
                    from nothingup.kernel import quant_train

                    req_recipe = None if want_fp8 == "auto" else quant_train.fp8_recipe(want_fp8)
                    unready = quant_train.fp8_unready(req_recipe, backend=exec_profile.fp8_backend)
                    if unready is None:
                        fp8_name = quant_train.select_fp8_recipe(
                            requested=want_fp8, width=int(m["width"]), backend=exec_profile.fp8_backend, log=log
                        )
                        n_fp8, n_lin, share = quant_train.enable_fp8(
                            raw_model, recipe=fp8_name, backend=exec_profile.fp8_backend
                        )
                        cursor.fp8_active = True
                        cursor.fp8_recipe = fp8_name
                        if want_compile:
                            cursor.fwd = torch.compile(raw_model, mode=compile_mode)
                        log(f"phase[{activated.index}] enabled FP8 ({fp8_name}, backend={exec_profile.fp8_backend}): {n_fp8}/{n_lin} linears ({share:.0%})")
                    elif want_fp8 != "auto":
                        raise UnsupportedSpec(f"phase {activated.name!r} fp8={want_fp8!r}: {unready}")
                elif want_fp8 is False and cursor.fp8_active:
                    from nothingup.kernel import quant_train

                    n_restored = quant_train.disable_fp8(raw_model)
                    cursor.fp8_active = False
                    cursor.fp8_recipe = None
                    if want_compile and n_restored > 0:
                        cursor.fwd = torch.compile(raw_model, mode=compile_mode)
                    log(f"phase[{activated.index}] disabled FP8 -> clean BF16 cooldown ({n_restored} linears restored)")
                log(
                    f"curriculum phase[{activated.index}] '{activated.name}' at step {at_step}: "
                    f"ctx={activated.context} pos={activated.positions} fp8={cursor.fp8_active} "
                    f"mtp_w={cursor.mtp_weight:.3g} mtp_frac={cursor.mtp_token_frac:g} sched={activated.schedule} loss_mask={activated.loss_mask}"
                )
                if activated.sparse is not None and hasattr(raw_model, "set_sparse_mode"):
                    raw_model.set_sparse_mode(activated.sparse)
                    if activated.sparse == "warm":
                        if zero1_opt is not None:
                            raise UnsupportedSpec(f"phase {activated.name!r} sparse: warm holds the weights still on "
                                                  "one optimiser, not the sharded one (optim.zero1)")
                        cursor.sparse_hold = {k: v.detach().clone() for k, v in master.items() if ".indexer." not in k}
                    else:
                        cursor.sparse_hold = None
                    log(f"phase[{activated.index}] sparse attention {activated.sparse}"
                        + (": only the scorer learns" if activated.sparse == "warm" else ""))
                if activated.ffn_deadzone_tau is not None and hasattr(raw_model, "set_ffn_deadzone"):
                    dz_mode = activated.ffn_deadzone_mode or "soft"
                    n_dz = raw_model.set_ffn_deadzone(activated.ffn_deadzone_tau, dz_mode)
                    log(f"phase[{activated.index}] ffn_deadzone: tau={activated.ffn_deadzone_tau:g} mode={dz_mode} ({n_dz} modules)")
                if (
                    activated.freeze_backbone is not None or activated.train_projectors is not None
                ) and hasattr(raw_model, "set_multimodal_freeze"):
                    mm_counts = raw_model.set_multimodal_freeze(
                        freeze_backbone=activated.freeze_backbone,
                        train_projectors=activated.train_projectors,
                    )
                    log(
                        f"phase[{activated.index}] multimodal freeze: "
                        f"freeze_backbone={activated.freeze_backbone} train_projectors={activated.train_projectors} "
                        f"({mm_counts['trainable_params']:,} trainable / {mm_counts['frozen_params']:,} frozen)"
                    )
                if activated.qat and not cursor.qat_enabled:
                    q_dict = activated.qat if isinstance(activated.qat, dict) else {"scheme": "w4a16"}
                    _switch_qat(q_dict, at_step)
                ph_o = (
                    {**cursor.base_o_pass, "micro_batch": int(activated.micro_batch)}
                    if activated.micro_batch
                    else dict(cursor.base_o_pass)
                )
                cursor.active_o_pass = ph_o
                _write_receipt(at_step)
            else:
                cur_ph = curriculum_ctrl.phase_for_step(at_step)
                cur_ctx = int(cur_ph.context)
        seg_rows_here = max(1, int(stream.tokens_per_step) // cur_ctx) // dist_ctx.world_size
        cur_o = cursor.active_o_pass
        if cur_o.get("micro_batch") and int(cur_o["micro_batch"]) > seg_rows_here * cur_ctx:
            cur_o = {**cur_o, "micro_batch": seg_rows_here * cur_ctx}
            cursor.active_o_pass = cur_o
        return T.micro_rows(cur_o, cur_ctx, seg_rows_here)

    def _cpu_segment(seg_start: int, seg_end: int):
        for b in stream.iter_from(seg_start):
            if b.step >= seg_end:
                break
            arr = np.asarray(b.tokens, dtype=np.int64)
            if _bg_loss_mask_fn is not None:
                x_np, y_np = arr[:, :-1], arr[:, 1:]
                m_np = _bg_loss_mask_fn(x_np, y_np)
                y_masked = np.where(m_np > 0, y_np, -100).astype(np.int64)
                yield (
                    b,
                    torch.as_tensor(np.ascontiguousarray(x_np), dtype=torch.long, device=dev),
                    torch.as_tensor(np.ascontiguousarray(y_masked), dtype=torch.long, device=dev),
                    int((m_np > 0).sum()),
                )
            else:
                yield b, torch.as_tensor(arr, dtype=torch.long, device=dev)

    def _segmented_loader():
        from nothingup.kernel.train_helpers import compute_curriculum_segments

        for seg_start, seg_end in compute_curriculum_segments(start, total, curriculum_ctrl):
            if seg_end <= seg_start:
                continue
            seg_mr = _apply_phase_setup(seg_start)
            if dev.type == "cuda":
                yield from megashards.PrefetchedLoader(
                    stream,
                    seg_start,
                    device=dev,
                    prefetch=4,
                    stop_step=seg_end,
                    loss_mask_fn=_bg_loss_mask_fn,
                    doc_eos_id=_bg_doc_eos,
                    micro_rows=seg_mr,
                    static_cu_seqlens_len=static_cu_seqlens_len if _bg_doc_eos is not None else None,
                    topk_reader=dtk_reader,
                    topk_dist_rank=dist_ctx.rank,
                    topk_world_size=dist_ctx.world_size,
                    topk_pre_sharded=pre_sharded,
                )
            else:
                yield from _cpu_segment(seg_start, seg_end)

    loader = _segmented_loader()
    from nothingup.kernel.trainer import StepResult, TrainerEngine, TrainerRuntime

    class TorchStepEngine:
        def step_item(self, loader_item) -> StepResult:
            step = vctx.cursor.step
            if vctx.resources.profiler is not None:
                vctx.resources.profiler.before(step)
            t0 = time.time()
            unpacked = unpack_batch(vctx, loader_item)
            sched = advance_schedules(
                vctx,
                step,
                apply_phase_setup_fn=_apply_phase_setup,
                switch_qat_fn=_switch_qat,
                write_receipt_fn=_write_receipt,
            )
            aux = prepare_auxiliary_batches(vctx, unpacked, step, riddle_batch_fn=riddle_batch)
            bwd = forward_backward_microbatches(vctx, unpacked, sched, aux, step, loss_fn=loss_fn)
            sync_now = sync_step(step + 1)
            opt_res = apply_optimizer_and_ema(vctx, bwd, sched, sync_now=sync_now, drain_pending_fn=drain_pending)
            return record_step_telemetry(
                vctx,
                unpacked,
                sched,
                aux,
                bwd,
                opt_res,
                t0=t0,
                sync_now=sync_now,
                compile_cache_mod=compile_cache,
                step_profile_mod=step_profile,
            )

        def run_eval(self, step_idx: int):
            return run_torch_eval(vctx, step_idx)

        def score_checkpoint(self, step_idx: int):
            """The held-out loss on the charter's fixed unread set, whatever the training loss is doing."""
            score_torch_unread(vctx, step_idx)

        def verify_checkpoint(self, path):
            return verify_torch_checkpoint(vctx, path)

        @property
        def handles_async_upload(self) -> bool:
            """True when `save_torch_checkpoint` enqueues `ckpt_uploader` via async writer's `on_complete`."""
            return bool(vctx.resources.async_ckpt_writer is not None and vctx.resources.zero1_opt is None)

        def save_checkpoint(
            self,
            step_idx: int,
            toks: int,
            wall: float,
            *,
            is_plateau: bool = False,
            is_phase_boundary: bool = False,
        ):
            if vctx.resources.ema_cpu_runner is not None:
                vctx.cursor.ema_weights = vctx.resources.ema_cpu_runner.flush()
            saved, vctx.cursor.ema_weights = save_torch_checkpoint(
                vctx,
                step_idx,
                toks,
                wall,
                is_plateau=is_plateau,
                is_phase_boundary=is_phase_boundary,
            )
            return saved

    def _sync_stop_recall(stopping_in: bool, recall_in: str | None) -> tuple[bool, str | None]:
        if not dist_ctx.is_distributed:
            return stopping_in, recall_in
        said_stop, said_recall = distributed.main_says([float(stopping_in), float(bool(recall_in))], dist_ctx, dev)
        rec_out = recall_in if recall_in else ("recalled on the main card" if said_recall else None)
        return bool(said_stop), rec_out

    # The receipt, on every start and resume before a step is taken, and again at every phase change. The
    # first phase's settings (FP8, MTP, QAT, the stream) are applied first, so what is read is what trains.
    if curriculum_ctrl is None:
        if qat_cfg and start >= qat_start_step:
            _switch_qat(qat_cfg, start)
        _write_receipt(start)
    else:
        _apply_phase_setup(start)  # writes it, as at every later phase change

    try:
        runtime = TrainerRuntime(
            metrics_sink=buf,
            loader=loader,
            rec=rec,
            log=log,
            stop_watcher=stop,
            stop_after=stop_after,
            plateau_step=plateau_step,
            boundary_steps=boundary_steps,
            milestones=ms,
            judged_milestones=judged_milestones,
            is_main=dist_ctx.is_main,
            sync_stop_recall=_sync_stop_recall,
            sync_scalar=lambda x: float(distributed.main_says([x], dist_ctx, dev)[0]),
            barrier_fn=lambda: distributed.barrier(dist_ctx),
            ckpt_uploader=ckpt_uploader,
            retain_fn=lambda: T.retain(spec, rid, log, rec),
        )
        res_out = cast(
            dict[str, Any],
            TrainerEngine.from_context(
                vctx,
                cast(Any, TorchStepEngine()),
                runtime=runtime,
                wall_before=wall_before,
            ).run(),
        )
        if ema_cpu_runner is not None:
            ema_cpu_runner.flush()
        if async_ckpt_writer is not None:
            async_ckpt_writer.flush()
        return res_out
    finally:
        if online_teacher is not None:
            online_teacher.close()
        if async_ckpt_writer is not None:
            async_ckpt_writer.flush()
        execution_mod._ACTIVE_PROFILE.reset(_exec_prof_token)
