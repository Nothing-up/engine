"""Unit tests for Phase 6B: `VoyageContext` domain state & factored PyTorch step words."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from nothingup.kernel import (  # noqa: E402
    torch_ckpt_helpers,
    torch_eval_helpers,
    train_common,
    train_torch,
)
from nothingup.kernel.async_ckpt import AsyncCheckpointWriter  # noqa: E402
from nothingup.kernel.step_torch import AdamW  # noqa: E402
from nothingup.kernel.trainer import StepResult, TrainerEngine, TrainerRuntime  # noqa: E402
from nothingup.kernel.voyage_state import (  # noqa: E402
    StepCursor,
    VoyageContext,
    VoyageResources,
    VoyageSpec,
)


def _tiny_ctx(
    *,
    total_steps: int = 10,
    start_step: int = 0,
    is_main: bool = True,
    world_size: int = 1,
    o_cfg: dict | None = None,
    **spec_kw,
) -> VoyageContext:
    o = o_cfg or {"lr": 1e-3, "betas": [0.9, 0.95], "weight_decay": 0.01, "grad_clip": 1.0}
    raw_spec = {
        "seed": 7,
        "model": {"preset": "tiny", "context": 8},
        "optim": o,
        "eval": {"every_steps": 5, "evaluators": []},
        "checkpoint": {"every_steps": 5},
    }
    model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    params = dict(model.named_parameters())
    master = {k: p.detach().float().clone() for k, p in params.items()}
    opt = AdamW(o["lr"], o["betas"], o["weight_decay"], fused=False)
    dist_ctx = SimpleNamespace(rank=0 if is_main else 1, local_rank=0, world_size=world_size, is_main=is_main, is_distributed=world_size > 1)
    logs: list[str] = []
    vspec = VoyageSpec(
        run_id="r" * 40,
        spec=raw_spec,
        total_steps=total_steps,
        start_step=start_step,
        tokeniser_id="tiny-tok",
        every_eval=5,
        grad_clip=float(o.get("grad_clip", 1.0)),
        o_cfg=o,
        m_cfg=raw_spec["model"],
        **spec_kw,
    )
    vres = VoyageResources(
        raw_model=model,
        master=master,
        params=params,
        opt=opt,
        dev=torch.device("cpu"),
        dist_ctx=dist_ctx,
        rec=MagicMock(),
        log=logs.append,
        buf=MagicMock(),
        run_state=MagicMock(),
        lr_fn=lambda s: float(o["lr"]) * (1.0 - 0.1 * s),
        distributed_mod=SimpleNamespace(
            all_reduce_grads=lambda _g, _c: None,
            all_reduce_weighted_grads=lambda _g, _w, _c: None,
            all_reduce_mean=lambda t, _c: t,
            all_reduce_weighted_mean=lambda t, _w, _c: t,
            all_reduce_op=lambda t, _c, _op="mean": t,
            shard_batch=lambda x, y, _c: (x[:1], y[:1]),
            zero1_overlap_wanted=lambda: False,
        ),
        packing_mod=SimpleNamespace(
            assistant_loss_mask_vec=lambda x_np, y_np, _ids: (y_np >= 2).astype(np.float32)
        ),
    )
    cursor = StepCursor(step=start_step, fwd=model, active_o_pass={}, base_o_pass={})
    return VoyageContext(spec=vspec, resources=vres, cursor=cursor)


def test_voyage_spec_immutable_and_context_is_main():
    ctx = _tiny_ctx(is_main=True)
    assert ctx.is_main is True
    with pytest.raises(FrozenInstanceError):
        ctx.spec.total_steps = 99  # type: ignore[misc]

    ctx_worker = _tiny_ctx(is_main=False, world_size=2)
    assert ctx_worker.is_main is False

    ctx_no_dist = _tiny_ctx()
    ctx_no_dist.resources.dist_ctx = None
    assert ctx_no_dist.is_main is True


def test_unpack_batch_plain_dynamic_mask_and_sharding():
    ctx = _tiny_ctx(world_size=1)
    batch = SimpleNamespace(book_index=np.array([0, 1]))
    tokens = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    # Plain tokens
    u = train_torch.unpack_batch(ctx, (batch, tokens))
    assert torch.equal(u.x, tokens[:, :-1])
    assert torch.equal(u.y, tokens[:, 1:])
    assert u.valid_count is None

    # Dynamic assistant mask via StepCursor (no 1-element list box!)
    ctx.cursor.active_phase_loss_mask = "assistant"
    ctx.resources.phase_span_ids = {"dummy": True}
    u_masked = train_torch.unpack_batch(ctx, (batch, tokens))
    # Mock masks targets < 2 to -100
    expected_y = torch.tensor([[2, 3, 4], [-100, 2, 3]], dtype=torch.long)
    assert torch.equal(u_masked.y, expected_y)

    # Distributed unsharded pre-masked batch updates valid_count after shard_batch
    ctx_d = _tiny_ctx(world_size=2, pre_sharded=False)
    ctx_d.resources.bg_loss_mask_fn = lambda *_a: None
    x_pre = torch.tensor([[1, 2], [3, 4]])
    y_pre = torch.tensor([[2, -100], [4, 5]])
    u_d = train_torch.unpack_batch(ctx_d, (batch, x_pre, y_pre, 3.0))
    assert u_d.x.shape == (1, 2)
    assert u_d.valid_count == pytest.approx(1.0)


def test_advance_schedules_stretch_qat_and_muon_lr():
    o = {
        "lr": 1e-3,
        "betas": [0.9, 0.95],
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "muon": {"lr": 0.02},
    }
    ctx = _tiny_ctx(
        o_cfg=o,
        stretch_cfg={"at_step": 3, "rope_base": 500000, "yarn_factor": 4.0},
        qat_cfg={"scheme": "w4a16"},
        qat_start_step=4,
    )
    stretch_calls: list[tuple] = []
    ctx.resources.raw_model.set_stretch = lambda **kw: stretch_calls.append((kw["rope_base"], kw["yarn_factor"]))
    ctx.resources.muon = SimpleNamespace(learning_rate=0.0, rms_match=False)
    qat_calls: list[int] = []
    receipt_calls: list[int] = []

    def _sw(_cfg, at):
        ctx.cursor.qat_enabled = True
        qat_calls.append(at)

    s2 = train_torch.advance_schedules(ctx, 2, switch_qat_fn=_sw, write_receipt_fn=receipt_calls.append)
    assert not ctx.cursor.stretch_applied
    assert not ctx.cursor.qat_enabled
    assert s2.lr == pytest.approx(8e-4)
    assert ctx.resources.opt.learning_rate == pytest.approx(8e-4)
    assert ctx.resources.muon.learning_rate == pytest.approx(8e-4 * 20.0)

    # Step 3 triggers stretch once
    train_torch.advance_schedules(ctx, 3, switch_qat_fn=_sw, write_receipt_fn=receipt_calls.append)
    assert ctx.cursor.stretch_applied is True
    assert stretch_calls == [(500000, 4.0)]

    # Step 4 triggers QAT + receipt once (stretch does not re-fire)
    train_torch.advance_schedules(ctx, 4, switch_qat_fn=_sw, write_receipt_fn=receipt_calls.append)
    assert ctx.cursor.qat_enabled is True
    assert stretch_calls == [(500000, 4.0)]
    assert qat_calls == [4]
    assert receipt_calls == [4]

    # Step 5 does not re-fire QAT
    train_torch.advance_schedules(ctx, 5, switch_qat_fn=_sw, write_receipt_fn=receipt_calls.append)
    assert qat_calls == [4]


def test_prepare_auxiliary_batches_and_local_weight():
    ctx = _tiny_ctx(world_size=2, riddle_cfg={"enabled": True})
    unpacked = train_torch.unpack_batch(
        ctx,
        (SimpleNamespace(book_index=np.array([0])), torch.tensor([[1, 2, 3], [4, 5, 6]])),
    )
    unpacked.valid_count = 7.0
    ctx.resources.bg_loss_mask_fn = lambda *_a: None

    aux = train_torch.prepare_auxiliary_batches(
        ctx, unpacked, 3, riddle_batch_fn=lambda s: {"riddle_step": s}
    )
    assert aux.rb == {"riddle_step": 3}
    assert aux.local_w == pytest.approx(7.0)
    assert aux.split is False
    assert aux.use_zero1_overlap is False


def test_step_words_end_to_end_ema_sparse_hold_deferred_and_nan_guard():
    ctx = _tiny_ctx(ema_cfg={"decay": 0.5, "start_frac": 0.0, "every_steps": 1}, ema_decay=0.5, ema_start_step=1, ema_every=1)
    # Hold layer 0 fixed (sparse warm phase)
    held_w0 = ctx.resources.master["0.weight"].clone()
    ctx.cursor.sparse_hold = {"0.weight": held_w0.clone()}
    orig_w1 = ctx.resources.master["1.weight"].clone()

    def loss_fn(x, y, **_kw):
        out = ctx.resources.raw_model(x)
        loss = ((out - y) ** 2).mean()
        pw = ((out - y) ** 2).mean(dim=1)
        return loss, pw, torch.zeros(3)

    x = torch.randn(2, 4)
    y = torch.randn(2, 4)
    unpacked = train_torch.UnpackedBatch(batch=SimpleNamespace(book_index=np.array([0, 1])), x=x, y=y)
    sched = train_torch.advance_schedules(ctx, 0)
    aux = train_torch.prepare_auxiliary_batches(ctx, unpacked, 0)

    # Deferred sync step (sync_now=False) appends to cursor.pending and returns deferred_sync=1.0
    bwd1 = train_torch.forward_backward_microbatches(ctx, unpacked, sched, aux, 0, loss_fn=loss_fn)
    opt_res1 = train_torch.apply_optimizer_and_ema(ctx, bwd1, sched, sync_now=False)
    res1 = train_torch.record_step_telemetry(ctx, unpacked, sched, aux, bwd1, opt_res1, t0=0.0, sync_now=False)
    assert isinstance(res1, StepResult)
    assert res1.extras["deferred_sync"] == 1.0
    assert ctx.cursor.step == 1
    assert ctx.cursor.tokens_seen == x.numel()
    assert len(ctx.cursor.pending) == 1
    # sparse_hold kept layer 0 unchanged while layer 1 moved
    assert torch.equal(ctx.resources.master["0.weight"], held_w0)
    assert not torch.equal(ctx.resources.master["1.weight"], orig_w1)
    # EMA initialized after step 1
    assert ctx.cursor.ema_updates == 1
    assert ctx.cursor.ema_weights is not None

    # Sync step drains pending row before current row and updates EMA + last_xy
    bwd2 = train_torch.forward_backward_microbatches(ctx, unpacked, sched, aux, 1, loss_fn=loss_fn)

    def _drain(t):
        return train_torch.drain_pending_steps(ctx.cursor.pending, t, books=MagicMock(), step=ctx.cursor.step, sync_every=2)

    opt_res2 = train_torch.apply_optimizer_and_ema(ctx, bwd2, sched, sync_now=True, drain_pending_fn=_drain)
    assert len(opt_res2.drained) == 1
    res2 = train_torch.record_step_telemetry(ctx, unpacked, sched, aux, bwd2, opt_res2, t0=0.0, sync_now=True)
    assert "deferred_sync" not in res2.extras
    assert ctx.cursor.step == 2
    assert ctx.cursor.ema_updates == 2
    assert ctx.cursor.last_xy[0] is x and ctx.cursor.last_xy[1] is y
    assert ctx.resources.buf.add.call_count == 2  # drained step 1, then step 2

    # Non-finite loss raises FloatingPointError BEFORE weights update
    snap_w1 = ctx.resources.master["1.weight"].clone()
    bad_bwd = train_torch.BackwardResult(
        loss_mean=torch.tensor(float("nan")),
        per_window=torch.tensor([float("nan"), float("nan")]),
        sl=torch.zeros(3),
        grads=bwd2.grads,
        owned_grads=None,
        gnorm=torch.tensor(1.0),
        loss_all=torch.tensor(float("nan")),
        ce_t=torch.tensor(float("nan")),
        mtp_t=None,
        packed_t=torch.tensor([1.0, float("nan"), float("nan"), float("nan"), float("nan")]),
        has_mtp_t=False,
    )
    with pytest.raises(FloatingPointError, match="not both finite"):
        train_torch.apply_optimizer_and_ema(
            ctx, bad_bwd, sched, sync_now=True, drain_pending_fn=lambda t: ([], t.tolist())
        )
    assert torch.equal(ctx.resources.master["1.weight"], snap_w1)


def test_context_based_receipt_eval_and_checkpoint_helpers(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(train_common, "checkpoint_root", lambda _rid: tmp_path / "ckpts")
    ctx_worker = _tiny_ctx(is_main=False, world_size=2)
    assert torch_eval_helpers.write_training_receipt(ctx_worker, 0) is None
    saved_w, _ = torch_ckpt_helpers.save_torch_checkpoint(ctx_worker, 1, 8, 1.0)
    assert saved_w is None

    ctx = _tiny_ctx(is_main=True, ema_decay=0.9)
    ctx.cursor.ema_weights = {k: v.clone() for k, v in ctx.resources.master.items()}
    ctx.cursor.ema_updates = 3

    # Sync checkpoint write + verify
    saved_path, ema_out = torch_ckpt_helpers.save_torch_checkpoint(ctx, 2, 16, 1.5, is_plateau=True)
    assert saved_path is not None and Path(saved_path).is_dir()
    assert (Path(saved_path) / "model.safetensors").exists()
    assert (Path(saved_path) / "ema.safetensors").exists()
    assert (Path(saved_path) / "optimizer.safetensors").exists()
    assert ema_out is ctx.cursor.ema_weights
    assert torch_ckpt_helpers.verify_torch_checkpoint(ctx, saved_path) == []

    # Async checkpoint write flushes cleanly on total step
    ctx.resources.async_ckpt_writer = AsyncCheckpointWriter()
    saved_async, _ = torch_ckpt_helpers.save_torch_checkpoint(ctx, ctx.spec.total_steps, 80, 5.0)
    assert saved_async is not None and Path(saved_async).is_dir()
    assert (Path(saved_async) / "state.json").exists()

    # Receipt helper delegates cleanly using VoyageContext
    from nothingup.kernel import receipt as receipt_mod

    monkeypatch.setattr(
        receipt_mod,
        "build_receipt",
        lambda *_a, **kw: {"phase_index": kw["phase_index"], "mtp_weight": kw["mtp_weight"]},
    )
    monkeypatch.setattr(receipt_mod, "compare_receipt", lambda *_a: [])
    monkeypatch.setattr(receipt_mod, "record_receipt", lambda _rec, _rid, _at, _r: "deadbeef" * 8)
    fp = torch_eval_helpers.write_training_receipt(ctx, 0)
    assert fp == "deadbeef" * 8

    # Eval and unread scoring helpers use ctx.cursor.last_xy cleanly
    seen_eval: list = []
    monkeypatch.setattr(train_common, "read_voyage", lambda *a, **k: (seen_eval.append(a[2]), {"loss": 1.0})[1])
    monkeypatch.setattr(train_common, "score_unread", lambda *a, **k: seen_eval.append(("unread", a[2])))
    ctx.cursor.last_xy = (torch.zeros(1, 2), torch.zeros(1, 2))
    adapt_calls: list = []
    ctx.resources.adapt = SimpleNamespace(after_reading=lambda s, *_a: adapt_calls.append(s))
    out_ev = torch_eval_helpers.run_torch_eval(ctx, 5)
    assert out_ev == {"loss": 1.0}
    assert adapt_calls == [5]
    torch_eval_helpers.score_torch_unread(ctx, 5)
    assert ("unread", 5) in seen_eval


def test_trainer_engine_from_context(monkeypatch):
    ctx = _tiny_ctx(total_steps=2, start_step=0)
    steps_run: list[int] = []

    class FakeStepEngine:
        def step_item(self, item):
            steps_run.append(item)
            return StepResult(loss=1.0, tokens=8, lr=1e-3, extras={"step": item, "tokens_seen": item * 8})

        def run_eval(self, _step):
            return {}

        def save_checkpoint(self, _step, _toks, _wall, **_kw):
            return None

    monkeypatch.setattr(train_common, "end_finished", lambda *a, **k: {"status": "finished", "step": k["step"]})
    rt = TrainerRuntime(loader=iter([1, 2]), rec=MagicMock(), log=lambda _s: None, is_main=True)
    out = TrainerEngine.from_context(ctx, FakeStepEngine(), runtime=rt).run()
    assert out == {"status": "finished", "step": 2}
    assert steps_run == [1, 2]
