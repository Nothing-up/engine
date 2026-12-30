"""Comprehensive audit tests for the 6 Hargrave 333M Flagship Cost, Kernel & Speedup workstreams."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nothingup.kernel import (  # noqa: E402
    distill,
    distributed,
    execution,
    megashards,
    pass_trial,
    step_torch,
    train_torch,
    triton_kernels,
)
from nothingup.kernel.models import gpt_torch_ext_mhc as mhc_mod  # noqa: E402
from nothingup.kernel.models import gpt_torch_ext_primitives as gtp  # noqa: E402
from nothingup.kernel.models.gpt_torch_ext import Block  # noqa: E402
from nothingup.kernel.models.gpt_torch_ext_primitives import RMSNorm  # noqa: E402
from nothingup.kernel.spec import RunSpec  # noqa: E402
from nothingup.kernel.voyage_state import (  # noqa: E402
    AuxBatches,
    BackwardResult,
    ScheduleState,
    StepCursor,
    UnpackedBatch,
    VoyageContext,
    VoyageResources,
    VoyageSpec,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# WS1: Zero-waste z_loss + checkpointed chunks + sync_every>1 + async Top-K
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kl_mode", ["forward", "reverse", "jsd"])
@pytest.mark.parametrize("temperature", [1.0, 1.7])
def test_ws1_chunked_topk_kl_ce_zloss_and_checkpoint_exact_grads(kl_mode: str, temperature: float) -> None:
    torch.manual_seed(17)
    B, T, C, V, K = 2, 5, 16, 48, 6
    h_base = torch.randn(B, T, C, dtype=torch.float32)
    w_base = torch.randn(V, C, dtype=torch.float32)
    y = torch.randint(0, V, (B, T), dtype=torch.long)
    y[0, 2] = -100  # ignored token
    topk_ids = torch.randint(0, V, (B, T, K), dtype=torch.int32)
    topk_lp = F.log_softmax(torch.randn(B, T, K), dim=-1).to(torch.float16)
    mask = torch.ones(B, T, dtype=torch.float32)
    mask[1, 0] = 0.0
    z_loss = 2.5e-4
    scale = 0.85

    # Reference: unchunked full-vocab forward + autograd
    h_ref = h_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    logits = F.linear(h_ref, w_ref).float() * scale
    ce_tok = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none", ignore_index=-100).reshape(B, T)
    kl_tok = distill._topk_divergence_per_token(
        logits, topk_ids.long(), topk_lp.float(), temperature, kl_mode, 0.35
    )
    m = mask * (y != -100).float()
    denom = m.sum().clamp(min=1.0)
    ce_ref = (ce_tok * m).sum() / denom
    kl_ref = (kl_tok * m).sum() / denom
    z_ref = torch.logsumexp(logits, dim=-1).pow(2).mean()
    tot_ref = 0.4 * ce_ref + 0.6 * kl_ref + z_loss * z_ref
    tot_ref.backward()

    # Candidate: checkpointed chunked (chunk=3 < B*T=10 so checkpointing triggers!) + compact int32/fp16
    h_got = h_base.clone().requires_grad_(True)
    w_got = w_base.clone().requires_grad_(True)
    tot_got, ce_got, kl_got = distill.chunked_topk_kl_ce_loss(
        h_got,
        w_got,
        y,
        topk_ids,
        topk_lp,
        alpha=0.6,
        temperature=temperature,
        scale=scale,
        loss_mask=mask,
        chunk=3,
        kl_mode=kl_mode,
        jsd_beta=0.35,
        z_loss=z_loss,
        checkpoint_chunks=True,
    )
    tot_got.backward()

    assert torch.allclose(tot_got, tot_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ce_got, ce_ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(kl_got, kl_ref.detach(), atol=1e-5, rtol=1e-5)
    assert h_got.grad is not None and w_got.grad is not None
    assert torch.allclose(h_got.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_got.grad, w_ref.grad, atol=1e-5, rtol=1e-5)


def test_ws1_prefetched_loader_async_topk_compact_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    vocab = 70000  # forces uint32 on disk, int32 in compact staging
    n_tok = 64
    k = 8
    ids = rng.integers(0, vocab, size=(n_tok, k), dtype=np.uint32)
    lps = -rng.random((n_tok, k), dtype=np.float32)
    pack_dir = distill.write_topk_logits(tmp_path / "tk", ids, lps, teacher_name="t", vocab_size=vocab)
    reader = distill.TopKLogitReader(pack_dir)

    # Tiny fake stream returning batches with aligned token_starts
    b_toks_0 = np.arange(0, 18, dtype=np.int64).reshape(2, 9)
    b_toks_1 = np.arange(16, 34, dtype=np.int64).reshape(2, 9)
    fake_batches = [
        SimpleNamespace(step=0, tokens=b_toks_0, token_starts=np.array([0, 8]), assistant_mask=None),
        SimpleNamespace(step=1, tokens=b_toks_1, token_starts=np.array([16, 24]), assistant_mask=None),
    ]

    class _FakeStream:
        def iter_from(self, _start):
            yield from fake_batches

    # Verify default (no topk_reader) preserves 2-tuple yield shape
    plain_items = list(megashards.PrefetchedLoader(_FakeStream(), 0, prefetch=2))
    assert len(plain_items) == 2 and len(plain_items[0]) == 2

    # Verify async topk_reader yields compact (int32, float16) matching topk_batch_slice
    items = list(
        megashards.PrefetchedLoader(
            _FakeStream(),
            0,
            prefetch=2,
            topk_reader=reader,
            topk_dist_rank=0,
            topk_world_size=1,
            topk_pre_sharded=True,
        )
    )
    assert len(items) == 2
    dist_ctx = SimpleNamespace(rank=0, world_size=1, is_distributed=False)
    for b, td, tkd in items:
        assert tkd[0].dtype == torch.int32
        assert tkd[1].dtype == torch.float16
        ref_ids, ref_lp = step_torch.topk_batch_slice(reader, b, 2, 8, b.step, dist_ctx, True, torch.device("cpu"))
        assert torch.equal(tkd[0], ref_ids)
        assert torch.equal(tkd[1], ref_lp)
        assert td.shape == (2, 9)

    # Verify multi-rank non-pre-sharded slicing picks rank 1's row slice
    items_r1 = list(
        megashards.PrefetchedLoader(
            _FakeStream(),
            0,
            prefetch=2,
            topk_reader=reader,
            topk_dist_rank=1,
            topk_world_size=2,
            topk_pre_sharded=False,
        )
    )
    b0, _td0, tkd0 = items_r1[0]
    assert tkd0[0].shape == (1, 8, k)
    dist_r1 = SimpleNamespace(rank=1, world_size=2, is_distributed=True)
    ref_ids_r1, ref_lp_r1 = step_torch.topk_batch_slice(reader, b0, 1, 8, 0, dist_r1, False, torch.device("cpu"))
    assert torch.equal(tkd0[0], ref_ids_r1)
    assert torch.equal(tkd0[1], ref_lp_r1)


def test_ws1_deferred_sync_packs_and_logs_distill_scalars() -> None:
    class _FakeBooks:
        def __init__(self):
            self.rows = []

        def add(self, idx, pw):
            self.rows.append((list(idx), list(pw)))

    class _FakeBuf:
        def __init__(self):
            self.entries = []

        def add(self, rid, step, vals):
            self.entries.append((rid, step, dict(vals)))

    books = _FakeBooks()
    buf = _FakeBuf()
    vctx = VoyageContext(
        spec=VoyageSpec(run_id="r1", spec={}, total_steps=4, start_step=0, tokeniser_id="t", sync_every=2),
        resources=VoyageResources(
            raw_model=nn.Identity(),
            master={},
            params={},
            opt=SimpleNamespace(apply=lambda *_a, **_kw: None),
            dtk_reader=object(),
            books=books,
            buf=buf,
            log=lambda _m: None,
        ),
        cursor=StepCursor(step=1, tokens_seen=0),
    )
    sched = ScheduleState(lr=1e-3, sw=0.0, hw_list=[], hw=None, on=None, idle=False)
    aux = AuxBatches(rb={}, tk_batch=None, hw_align=[], aw_now=0.0, split=False, local_w=None, use_zero1_overlap=False)
    unpacked1 = UnpackedBatch(
        batch=SimpleNamespace(book_index=np.array([0, 1])),
        x=torch.zeros(2, 4, dtype=torch.long),
        y=torch.zeros(2, 4, dtype=torch.long),
    )
    # Step 1 (deferred): pack [gnorm, loss_all, ce, dtk_ce, dtk_kl, pw0, pw1]
    t1 = torch.tensor([0.5, 2.5, 2.5, 3.0, 2.0, 2.9, 3.1], dtype=torch.float32)
    bwd1 = BackwardResult(
        loss_mean=t1[1], per_window=t1[5:], sl=torch.zeros(3), grads={}, owned_grads=None,
        gnorm=t1[0], loss_all=t1[1], ce_t=t1[2], mtp_t=None, packed_t=t1, has_mtp_t=False,
        dtk_ce_t=t1[3], dtk_kl_t=t1[4], has_dtk_t=True,
    )
    opt1 = train_torch.apply_optimizer_and_ema(vctx, bwd1, sched, sync_now=False)
    # Put sentinel in dtk_last that would crash if .item() were called on non-sync step
    vctx.cursor.dtk_last = {"ce_t": SimpleNamespace(item=lambda: (_ for _ in ()).throw(AssertionError("unexpected .item()")))}
    r1 = train_torch.record_step_telemetry(vctx, unpacked1, sched, aux, bwd1, opt1, t0=0.0, sync_now=False)
    assert r1.extras["deferred_sync"] == 1.0
    assert len(vctx.cursor.pending) == 1

    # Step 2 (sync): drain both step 1 and step 2 in one transfer
    t2 = torch.tensor([0.4, 2.1, 2.1, 2.4, 1.8, 2.2, 2.6], dtype=torch.float32)
    bwd2 = BackwardResult(
        loss_mean=t2[1], per_window=t2[5:], sl=torch.zeros(3), grads={}, owned_grads=None,
        gnorm=t2[0], loss_all=t2[1], ce_t=t2[2], mtp_t=None, packed_t=t2, has_mtp_t=False,
        dtk_ce_t=t2[3], dtk_kl_t=t2[4], has_dtk_t=True,
    )

    def _drain(cur_t):
        return step_torch.drain_pending_steps(vctx.cursor.pending, cur_t, books, vctx.cursor.step, 2)

    opt2 = train_torch.apply_optimizer_and_ema(vctx, bwd2, sched, sync_now=True, drain_pending_fn=_drain)
    assert opt2.dtk_ce_v == pytest.approx(2.4)
    assert opt2.dtk_kl_v == pytest.approx(1.8)
    assert opt2.pw == pytest.approx([2.2, 2.6])
    assert len(opt2.drained) == 1
    assert opt2.drained[0]["dtk_ce"] == pytest.approx(3.0)
    assert opt2.drained[0]["dtk_kl"] == pytest.approx(2.0)

    train_torch.record_step_telemetry(vctx, unpacked1, sched, aux, bwd2, opt2, t0=0.0, sync_now=True)
    assert len(buf.entries) == 2
    assert buf.entries[0][2]["distill/ce"] == pytest.approx(3.0)
    assert buf.entries[0][2]["distill/kl"] == pytest.approx(2.0)
    assert buf.entries[1][2]["distill/ce"] == pytest.approx(2.4)
    assert buf.entries[1][2]["distill/kl"] == pytest.approx(1.8)


def test_ws1_pack_megashard_topk_hf_batched_parity(tmp_path: Path) -> None:
    class _TinyTeacher(nn.Module):
        def __init__(self, v: int):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=v)
            torch.manual_seed(9)
            self.emb = nn.Embedding(v, 16)
            self.head = nn.Linear(16, v, bias=False)

        def forward(self, input_ids, attention_mask=None):
            x = self.emb(input_ids)
            return SimpleNamespace(logits=self.head(torch.cumsum(x, dim=1)))

    class _Tok:
        eos_id = 0

        def encode(self, s: str, add_special_tokens: bool = False):
            del add_special_tokens
            return [1, 2, 3][: len(s)]

    ms_dir = tmp_path / "ms"
    ms_dir.mkdir()
    toks = np.arange(1, 28, dtype=np.uint16) % 64
    toks.tofile(ms_dir / "shard-000.bin")
    (ms_dir / "manifest.json").write_text(
        json.dumps({"dtype": "uint16", "vocab_size": 64, "shards": [{"name": "shard-000.bin", "tokens": len(toks)}]}),
        encoding="utf-8",
    )
    teacher = _TinyTeacher(64)
    p1 = distill.pack_megashard_topk_hf(
        teacher, _Tok(), ms_dir, tmp_path / "p1", top_k=16, context=6, batch_size=1, persona_prompt="hi"
    )
    p8 = distill.pack_megashard_topk_hf(
        teacher, _Tok(), ms_dir, tmp_path / "p8", top_k=16, context=6, batch_size=8, persona_prompt="hi", dtype="bf16"
    )
    r1 = distill.TopKLogitReader(p1)
    r8 = distill.TopKLogitReader(p8)
    assert np.array_equal(r1.ids, r8.ids)
    assert np.allclose(r1.logprobs.astype(np.float32), r8.logprobs.astype(np.float32), atol=1e-4)
    assert r8.meta["k"] == 16 and r8.meta["dtype"] == "bf16"


# ---------------------------------------------------------------------------
# WS2: O(iters) Sinkhorn backward & fused mhc_read_rmsnorm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 4, 8])
@pytest.mark.parametrize("iters", [1, 5, 10, 20])
@pytest.mark.parametrize("scale", [1.0, 100.0])
def test_ws2_sinkhorn_o_iters_backward_exact(n: int, iters: int, scale: float) -> None:
    torch.manual_seed(101 + n * 7 + iters)
    x = (torch.rand(4, n, n, dtype=torch.float32) * 2.0 - 1.0) * scale
    x_ref = x.clone().requires_grad_(True)
    p_ref = mhc_mod.sinkhorn_knopp(x_ref, iters=iters, _force_torch=True)
    g_out = torch.randn_like(p_ref)
    (grad_ref,) = torch.autograd.grad(p_ref, x_ref, grad_outputs=g_out)

    p_st, log_fin, r_lse, c_lse = triton_kernels._sinkhorn_knopp_fwd_state_torch_ref(x, iters)
    assert torch.allclose(p_st, p_ref, atol=1e-6)
    assert torch.isfinite(log_fin).all() and torch.isfinite(r_lse).all() and torch.isfinite(c_lse).all()

    dx_o1 = triton_kernels._sinkhorn_knopp_bwd_o1_torch_ref(g_out, p_st, log_fin, r_lse, c_lse, iters)
    assert torch.isfinite(dx_o1).all()
    assert torch.allclose(dx_o1, grad_ref, atol=1e-5, rtol=1e-5)

    # Also test custom_op end-to-end autograd & meta fake-tensor tracing
    sk_op, _rd, _wr = triton_kernels._ensure_mhc_custom_ops()
    x_op = x.clone().requires_grad_(True)
    p_op = sk_op(x_op, iters)
    (dx_op,) = torch.autograd.grad(p_op, x_op, grad_outputs=g_out)
    assert torch.allclose(p_op, p_ref, atol=1e-6)
    assert torch.allclose(dx_op, grad_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("c_dim", [48, 128, 5000])
def test_ws2_mhc_read_rmsnorm_exact_and_block_wiring(c_dim: int) -> None:
    torch.manual_seed(23 + c_dim)
    B, T, N = 2, 3, 4
    X = torch.randn(B, T, N, c_dim, dtype=torch.float32)
    pre = torch.softmax(torch.randn(B, T, N, dtype=torch.float32), dim=-1)
    norm = RMSNorm(c_dim)

    # Reference: RMSNorm(MHCSublayer.read(...))
    xr = X.clone().requires_grad_(True)
    pr = pre.clone().requires_grad_(True)
    wr = norm.weight.detach().clone().requires_grad_(True)
    hr = (xr * pr.unsqueeze(-1)).sum(dim=-2)
    yr = F.rms_norm(hr, (c_dim,), wr, norm.eps)
    gy = torch.randn_like(yr)
    dx_r, dpre_r, dw_r = torch.autograd.grad(yr, (xr, pr, wr), grad_outputs=gy)

    # Candidate via custom_op (tests both <=4096 path and >4096 fallback)
    triton_kernels._ensure_mhc_custom_ops()
    xo = X.clone().requires_grad_(True)
    po = pre.clone().requires_grad_(True)
    wo = norm.weight.detach().clone().requires_grad_(True)
    yo = torch.ops.nothingup.mhc_read_rmsnorm_triton_state(xo, po, wo, float(norm.eps))[0]
    dx_o, dpre_o, dw_o = torch.autograd.grad(yo, (xo, po, wo), grad_outputs=gy)

    assert torch.allclose(yo, yr, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dx_o, dx_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dpre_o, dpre_r, atol=1e-4, rtol=1e-4)
    assert torch.allclose(dw_o, dw_r, atol=1e-5, rtol=1e-5)

    # Meta fake-tensor check
    with torch.device("meta"):
        ym, irm = torch.ops.nothingup.mhc_read_rmsnorm_triton_state(
            torch.empty(B, T, N, c_dim), torch.empty(B, T, N), torch.empty(c_dim), 1e-5
        )
        assert ym.shape == (B, T, c_dim) and irm.shape == (B * T,)


def test_ws2_mhc_sublayer_read_output_norm_dispatch_and_block_mhc_step(monkeypatch) -> None:
    sub = mhc_mod.MHCSublayer(32, streams=4)
    norm = RMSNorm(32)
    X = torch.randn(2, 4, 4, 32)
    pre = torch.softmax(torch.randn(2, 4, 4), dim=-1)

    hits: list[str] = []

    def _fake_fused(x_arg, pre_arg, w_arg, eps):
        hits.append("fused")
        return triton_kernels._mhc_read_rmsnorm_torch_ref(x_arg, pre_arg, w_arg, eps)

    monkeypatch.setenv("NOTHINGUP_KERNELS", "mhc")
    monkeypatch.setattr(triton_kernels, "has_triton", lambda: True)
    monkeypatch.setattr(triton_kernels, "triton_mhc_read_rmsnorm", _fake_fused)

    with patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda _self: True)):
        y_fused = sub.read(X, pre, output_norm=norm)
    assert hits == ["fused"]
    assert torch.allclose(y_fused, norm(sub.read(X, pre, _force_torch=True)), atol=1e-5)

    # LayerNorm falls back cleanly to plain read + LayerNorm without hitting fused read+RMSNorm kernel
    hits.clear()
    ln = nn.LayerNorm(32)
    monkeypatch.setattr(
        triton_kernels,
        "triton_mhc_read",
        lambda x_arg, pre_arg: (hits.append("plain_read"), sub.read(x_arg, pre_arg, _force_torch=True))[1],
    )
    with patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda _self: True)):
        y_ln = sub.read(X, pre, output_norm=ln)
    assert hits == ["plain_read"]
    assert torch.allclose(y_ln, ln(sub.read(X, pre, _force_torch=True)), atol=1e-5)

    # Block.mhc_step passes output_norm=self.ln1 / self.ln2
    from nothingup.kernel.models import registry

    mdl = registry.build(
        "gpt",
        "333m",
        64,
        16,
        "nope",
        backend="torch",
        kv_heads=1,
        layers=1,
        width=32,
        heads=2,
        feed_forward="swiglu",
        norm="rmsnorm",
        qk_norm=True,
        ext=json.dumps({"mhc": {"streams": 4, "sinkhorn_iters": 5}, "ffn_ratio": 2.0}),
    )
    blk = mdl.layers[0]
    assert isinstance(blk, Block)
    monkeypatch.setattr(
        blk.mhc1,
        "read",
        lambda x, p, output_norm=None, **_kw: (
            hits.append(f"m1:{output_norm is blk.ln1}") if output_norm is not None else None,
            (x.float() * p.float().unsqueeze(-1)).sum(dim=-2).to(x.dtype)
            if output_norm is None
            else output_norm((x.float() * p.float().unsqueeze(-1)).sum(dim=-2).to(x.dtype)),
        )[1],
    )
    monkeypatch.setattr(
        blk.mhc2,
        "read",
        lambda x, p, output_norm=None, **_kw: (
            hits.append(f"m2:{output_norm is blk.ln2}") if output_norm is not None else None,
            (x.float() * p.float().unsqueeze(-1)).sum(dim=-2).to(x.dtype)
            if output_norm is None
            else output_norm((x.float() * p.float().unsqueeze(-1)).sum(dim=-2).to(x.dtype)),
        )[1],
    )
    hits.clear()
    out, _own = blk.mhc_step(X)
    assert out.shape == X.shape
    assert hits == ["m1:True", "m2:True"]


# ---------------------------------------------------------------------------
# WS3: Float8Linear fused_linear_split, gdn2.qkv split, polar_express 4-step
# ---------------------------------------------------------------------------


def test_ws3_fused_linear_split_fp8_parity_and_fallback(monkeypatch) -> None:
    class Float8Linear(nn.Module):
        def __init__(self, in_f: int, out_f: int, config: str = "rowwise"):
            super().__init__()
            self.in_features = in_f
            self.out_features = out_f
            self.weight = nn.Parameter(torch.randn(out_f, in_f))
            self.bias = None
            self.config = config
            self.linear_mm_config = "mm_default"

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight)

    calls: list[tuple[int, int]] = []

    def _fake_fp8_mm(x, w_cat_t, _mm_cfg, _cfg):
        # Match real torchao.float8.float8_linear.matmul_with_hp_or_float8_args:
        # expects weight transposed to (in_features, sum_out_features).
        calls.append(tuple(w_cat_t.shape))
        return x @ w_cat_t

    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "1")
    monkeypatch.setattr(gtp, "_FP8_MM_CACHE", _fake_fp8_mm)

    owner = nn.Module()
    l1 = Float8Linear(16, 12)
    l2 = Float8Linear(16, 20)
    x = torch.randn(2, 5, 16, requires_grad=True)
    y1, y2 = gtp.fused_linear_split(owner, "_fused_fp8", x, (l1, l2))  # type: ignore[arg-type]
    assert calls == [(16, 32)]
    assert torch.allclose(y1, l1(x), atol=1e-6)
    assert torch.allclose(y2, l2(x), atol=1e-6)
    (y1.sum() + y2.sum()).backward()
    assert l1.weight.grad is not None and l2.weight.grad is not None

    # Missing linear_mm_config falls back cleanly without hitting fused helper
    calls.clear()
    l_no_mm = Float8Linear(16, 20)
    l_no_mm.linear_mm_config = None  # type: ignore[assignment]
    fn1, fn2 = gtp.fused_linear_split(owner, "_fused_fp8", x.detach(), (l_no_mm, l2))  # type: ignore[arg-type]
    assert calls == []
    assert torch.allclose(fn1, l_no_mm(x.detach())) and torch.allclose(fn2, l2(x.detach()))

    # Config mismatch falls back cleanly without hitting fused helper
    calls.clear()
    l3 = Float8Linear(16, 20, config="tensorwise")
    f1, f2 = gtp.fused_linear_split(owner, "_fused_fp8", x.detach(), (l1, l3))  # type: ignore[arg-type]
    assert calls == []
    assert torch.allclose(f1, l1(x.detach())) and torch.allclose(f2, l3(x.detach()))

    # Unavailable torchao helper falls back cleanly
    monkeypatch.setattr(gtp, "_FP8_MM_CACHE", None)
    f1b, f2b = gtp.fused_linear_split(owner, "_fused_fp8", x.detach(), (l1, l2))  # type: ignore[arg-type]
    assert calls == []
    assert torch.allclose(f1b, l1(x.detach())) and torch.allclose(f2b, l2(x.detach()))


def test_ws3_gdn2_qkv_muon_split_and_polar_express_default_steps(monkeypatch) -> None:
    torch.manual_seed(3)
    master = {"layers.0.gdn2.qkv.weight": torch.randn(48, 16, dtype=torch.float32)}
    grads = {"layers.0.gdn2.qkv.weight": torch.randn(48, 16, dtype=torch.float32)}

    # Spy on _orth to verify 3 slices of shape (16, 16) instead of 1 matrix of shape (48, 16)
    seen_shapes: list[tuple[int, ...]] = []
    muon = step_torch.Muon(0.01, 0.95, 0.0, ns_steps=4, decoupled_wd=True, rms_match=True, ortho_method="polar_express")
    orig_orth = muon._orth

    def _spy(us, use_bf16):
        seen_shapes.extend(tuple(u.shape) for u in us)
        return orig_orth(us, use_bf16)

    muon._orth = _spy  # type: ignore[method-assign]
    muon.apply(grads, master)
    assert seen_shapes == [(16, 16), (16, 16), (16, 16)]

    # Verify make_muon default ns_steps: 4 for polar_express, 5 for ns5
    base_o = {
        "name": "adamw+muon",
        "muon": {"lr": 0.002, "momentum": 0.95, "weight_decay": 0.05, "decoupled_wd": True, "rms_match": True},
    }
    m_pe, _ = step_torch.make_muon(base_o, master, lambda _m: None, ortho_method="polar_express")
    m_ns, _ = step_torch.make_muon(base_o, master, lambda _m: None, ortho_method="ns5")
    assert m_pe is not None and m_pe.ns_steps == 4
    assert m_ns is not None and m_ns.ns_steps == 5

    # Verify Zero1ShardedOptimizer default muon_ns_steps & gdn2.qkv 3-way split
    p = nn.Parameter(torch.randn(48, 16, dtype=torch.float32))
    ctx = distributed.DistContext()
    z1_pe = distributed.Zero1ShardedOptimizer({"layers.0.gdn2.qkv.weight": p}, ctx, muon_keys={"layers.0.gdn2.qkv.weight"}, muon_ortho="polar_express")
    z1_ns = distributed.Zero1ShardedOptimizer({"layers.0.gdn2.qkv.weight": p}, ctx, muon_keys={"layers.0.gdn2.qkv.weight"}, muon_ortho="ns5")
    assert z1_pe.muon_ns_steps == 4
    assert z1_ns.muon_ns_steps == 5

    z1_shapes: list[tuple[int, ...]] = []
    orig_mo = triton_kernels.muon_orthogonalize

    def _spy_mo(X, **kw):
        z1_shapes.append(tuple(X.shape))
        return orig_mo(X, **kw)

    monkeypatch.setattr(triton_kernels, "muon_orthogonalize", _spy_mo)
    z1_pe.apply_owned({"layers.0.gdn2.qkv.weight": torch.randn(48, 16)}, lr=1e-3, muon_lr=2e-3)
    assert z1_shapes == [(3, 16, 16)]


# ---------------------------------------------------------------------------
# WS4: Smart CUDA execution defaults & pass_trial selective_ckpt + headroom
# ---------------------------------------------------------------------------


def test_ws4_execution_cuda_defaults_cpu_compat_and_run_id_invariance(monkeypatch) -> None:
    monkeypatch.delenv("NOTHINGUP_FUSED_PROJ", raising=False)
    monkeypatch.delenv("NOTHINGUP_MUON_ORTHO", raising=False)
    monkeypatch.delenv("NOTHINGUP_DEFER_GEN_EVALS", raising=False)

    bare_spec = {"name": "test-run", "model": {"preset": "333m", "context": 2048}, "optim": {"batch_tokens": 4096}}
    # CPU defaults remain unchanged for existing unit tests
    monkeypatch.setattr(execution, "_has_cuda", lambda: False)
    cpu_prof = execution.resolve_execution_profile(bare_spec)
    assert cpu_prof.fused_projections is False
    assert cpu_prof.muon_ortho == "ns5"
    assert cpu_prof.defer_generative_evals is False

    # CUDA smart defaults kick in when execution: is absent
    monkeypatch.setattr(execution, "_has_cuda", lambda: True)
    cuda_prof = execution.resolve_execution_profile(bare_spec)
    assert cuda_prof.fused_projections is True
    assert cuda_prof.muon_ortho == "polar_express"
    assert cuda_prof.defer_generative_evals is True

    # Env override respected
    monkeypatch.setenv("NOTHINGUP_DEFER_GEN_EVALS", "0")
    assert execution.resolve_execution_profile(bare_spec).defer_generative_evals is False

    # RunSpec.run_id invariant to execution block
    with_exec = {
        **bare_spec,
        "tokeniser": {"id": "t", "kind": "byte-bpe", "vocab": 1024},
        "data": {"mix": {"a": 1.0}},
        "execution": {"fused_projections": True, "muon_ortho": "polar_express", "defer_generative_evals": True},
    }
    without_exec = {k: v for k, v in with_exec.items() if k != "execution"}
    assert RunSpec.from_dict(with_exec).run_id == RunSpec.from_dict(without_exec).run_id


def test_ws4_pass_trial_headroom_and_selective_ckpt(monkeypatch) -> None:
    assert pass_trial.HEADROOM_EAGER_LARGE == pytest.approx(0.82)
    assert pass_trial.headroom_for(32.0, eager=True) == pytest.approx(0.82)
    assert pass_trial.headroom_for(24.0, eager=True) == pytest.approx(0.5)

    captured: dict[str, object] = {}

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(16, 16))
            self.grad_checkpoint = False
            self.grad_checkpoint_mode = "off"

        def forward(self, x, return_hidden=True, **_kw):
            captured["gc"] = self.grad_checkpoint
            captured["mode"] = self.grad_checkpoint_mode
            return x.float().unsqueeze(-1).expand(*x.shape, 16) @ self.w

        def output_weight(self):
            return self.w

    monkeypatch.setattr(train_torch, "build_model", lambda *_a, **_kw: _FakeModel())
    spec = {
        "tokeniser": {"vocab": 16},
        "model": {"width": 16, "context": 8},
        "optim": {"batch_tokens": 16, "micro_batch": 8, "precision": "fp32"},
        "execution": {"selective_ckpt": "cheap_ops"},
    }
    res = pass_trial.time_pass(spec, 8, cards=1, steps=1, warm=0, eager=True)
    assert res["ms"] is not None
    assert captured == {"gc": True, "mode": "selective"}


# ---------------------------------------------------------------------------
# WS6: make_hargrave_4model_family flagship hulls + budget plan
# ---------------------------------------------------------------------------


def test_ws6_hargrave_flagship_hulls_two_stage_mtp_and_budget_plan() -> None:
    script = _REPO_ROOT / "scripts" / "make_hargrave_4model_family.py"
    spec_mod = importlib.util.spec_from_file_location("make_hargrave_4model_family_ws6", script)
    assert spec_mod is not None and spec_mod.loader is not None
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    trunk_run_ids: dict[str, str] = {}
    for hull in ("mhc-gdn2", "mhc-kda-gdn2"):
        fam = mod.build_family_specs(hull=hull, scale="333m")
        rep = mod.validate_specs(fam["runs"])
        assert rep["ok"] is True, rep["errors"]
        arm = rep["arms"]["hargrave-base-trunk"]
        trunk_run_ids[hull] = arm["run_id"]
        assert arm["tc128_aligned"] is True
        assert 330_000_000 <= arm["inference_params"] <= 345_000_000
        trunk = fam["runs"]["hargrave-base-trunk"]
        assert trunk["model"]["embed_dim"] == 512
        assert len(trunk["phases"]) == 2
        assert trunk["phases"][0]["mtp_weight"] == 0.1
        assert trunk["phases"][1]["mtp_weight"] == 0.0
        assert fam["runs"]["hargrave-base"]["phases"][0]["mtp_weight"] == 0.0
        # Default trunk is pure CE+MTP (no 90B teacher cost); 4 late branches carry OLMo-3-7B top-32 KD
        assert trunk["optim"].get("distill_topk") is None
        assert "olmo3-7b-instruct-k32" in fam["runs"]["hargrave-skeptic"]["optim"]["distill_topk"]["path"]
        ex = trunk["execution"]
        assert ex["fused_projections"] is True
        assert ex["muon_ortho"] == "polar_express"
        assert ex["selective_ckpt"] == "cheap_ops"
        assert ex["defer_generative_evals"] is True
        assert ex["compile_mode"] == "max-autotune-no-cudagraphs"
        assert ex["cuda_graphs"] == "auto"

        # Opt-in --trunk-distill attaches OLMo-3-7B base top-32 KD to trunk cleanly
        fam_td = mod.build_family_specs(hull=hull, scale="333m", trunk_distill=True)
        assert "olmo3-7b-base-k32" in fam_td["runs"]["hargrave-base-trunk"]["optim"]["distill_topk"]["path"]

        # 1B scale also validates cleanly
        fam_1b = mod.build_family_specs(hull=hull, scale="1b")
        rep_1b = mod.validate_specs(fam_1b["runs"])
        assert rep_1b["ok"] is True, rep_1b["errors"]
        assert rep_1b["arms"]["hargrave-base-trunk"]["tc128_aligned"] is True

    # Distinct hulls MUST produce distinct RunSpec.run_ids (no chartered.arm collision in Postgres!)
    assert trunk_run_ids["mhc-gdn2"] != trunk_run_ids["mhc-kda-gdn2"]
    p1 = mod.validate_specs(mod.build_pilot_specs(hull="mhc-gdn2"))
    p2 = mod.validate_specs(mod.build_pilot_specs(hull="mhc-kda-gdn2"))
    assert p1["arms"]["no-kd"]["run_id"] != p2["arms"]["no-kd"]["run_id"]

    # Optional 32B persona teacher mode
    fam_32p = mod.build_family_specs(hull="mhc-gdn2", teacher_mode="olmo3-7b-32b-persona")
    assert "olmo31-32b-instruct-k32" in fam_32p["runs"]["hargrave-skeptic"]["optim"]["distill_topk"]["path"]

    # Budget plan stays strictly < $500 under both teacher modes & both 50B/100B tiers
    for tmode in ("olmo3-7b", "olmo3-7b-32b-persona"):
        res = subprocess.run(
            [sys.executable, str(script), "--budget-plan", "--teacher-mode", tmode],
            check=True,
            capture_output=True,
            text=True,
        )
        plan = json.loads(res.stdout)
        assert plan["campaign_days"] == 14
        for tier_key in ("50B", "100B"):
            t = plan["tiers"][tier_key]
            assert t["under_500_usd"] is True
            assert t["kd_7b_tokens_B"] > 0
            assert (t["kd_32b_tokens_B"] > 0) == (tmode == "olmo3-7b-32b-persona")
            assert abs((t["week_1_usd"] + t["week_2_usd"]) - t["total_usd"]) < 0.02


@pytest.mark.parametrize("streams,c_dim", [(4, 64), (4, 128), (2, 48)])
def test_mhc_rmsnorm_linear_exact_fwd_bwd_and_meta(streams: int, c_dim: int) -> None:
    torch.manual_seed(101 + streams * 17 + c_dim)
    B, T = 2, 5
    D = streams * c_dim
    K = 2 * streams + streams * streams
    x = torch.randn(B, T, D, dtype=torch.float32)
    norm = RMSNorm(D)
    proj = nn.Linear(D, K, bias=False)

    # Reference: proj(RMSNorm(x))
    xr = x.clone().requires_grad_(True)
    nwr = norm.weight.detach().clone().requires_grad_(True)
    pwr = proj.weight.detach().clone().requires_grad_(True)
    flat_r = F.rms_norm(xr, (D,), nwr, norm.eps)
    yr = F.linear(flat_r, pwr)
    gy = torch.randn_like(yr)
    dx_r, dnw_r, dpw_r = torch.autograd.grad(yr, (xr, nwr, pwr), grad_outputs=gy)

    # Candidate via custom_op
    triton_kernels._ensure_mhc_custom_ops()
    xo = x.clone().requires_grad_(True)
    nwo = norm.weight.detach().clone().requires_grad_(True)
    pwo = proj.weight.detach().clone().requires_grad_(True)
    yo = torch.ops.nothingup.mhc_rmsnorm_linear_triton_state(xo, nwo, pwo, float(norm.eps))[0]
    dx_o, dnw_o, dpw_o = torch.autograd.grad(yo, (xo, nwo, pwo), grad_outputs=gy)

    assert torch.allclose(yo, yr, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dx_o, dx_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dnw_o, dnw_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dpw_o, dpw_r, atol=1e-5, rtol=1e-5)

    # BF16 numerical parity
    xb = x.to(torch.bfloat16).clone().requires_grad_(True)
    nwb = norm.weight.detach().to(torch.bfloat16).clone().requires_grad_(True)
    pwb = proj.weight.detach().to(torch.bfloat16).clone().requires_grad_(True)
    yb = torch.ops.nothingup.mhc_rmsnorm_linear_triton_state(xb, nwb, pwb, float(norm.eps))[0]
    dx_b, dnw_b, dpw_b = torch.autograd.grad(yb, (xb, nwb, pwb), grad_outputs=gy)
    assert yb.dtype == torch.float32
    assert torch.allclose(yb, yr, atol=2e-2, rtol=2e-2)
    assert torch.allclose(dx_b.float(), dx_r, atol=3e-2, rtol=3e-2)
    assert torch.allclose(dnw_b.float(), dnw_r, atol=5e-2, rtol=5e-2)
    assert torch.allclose(dpw_b.float(), dpw_r, atol=5e-2, rtol=5e-2)

    # Meta fake-tensor shapes
    with torch.device("meta"):
        ym, irm = torch.ops.nothingup.mhc_rmsnorm_linear_triton_state(
            torch.empty(B, T, D), torch.empty(D), torch.empty(K, D), 1e-5
        )
        assert ym.shape == (B, T, K) and ym.dtype == torch.float32
        assert irm.shape == (B * T,) and irm.dtype == torch.float32


def test_mhc_sublayer_coeffs_dispatches_to_fused_rmsnorm_linear_and_preserves_state_dict(monkeypatch) -> None:
    sub = mhc_mod.MHCSublayer(32, streams=4, sinkhorn_iters=5, dynamic=True)
    # State dict keys & shapes must remain 100% compatible with existing Phase B checkpoints
    sd = sub.state_dict()
    assert set(sd.keys()) == {
        "b_pre",
        "b_post",
        "b_res",
        "alpha_pre",
        "alpha_post",
        "alpha_res",
        "norm.weight",
        "proj.weight",
    }
    assert tuple(sd["norm.weight"].shape) == (128,)
    assert tuple(sd["proj.weight"].shape) == (24, 128)

    X = torch.randn(2, 4, 4, 32)
    pre_ref, post_ref, mix_ref = sub.coeffs(X, _force_torch=True)

    hits: list[str] = []

    def _fake_fused(x_arg, nw_arg, pw_arg, eps):
        hits.append("fused_coeffs")
        return triton_kernels._mhc_rmsnorm_linear_torch_ref(x_arg, nw_arg, pw_arg, eps)[0]

    monkeypatch.setenv("NOTHINGUP_KERNELS", "mhc")
    monkeypatch.setattr(triton_kernels, "has_triton", lambda: True)
    monkeypatch.setattr(triton_kernels, "triton_mhc_rmsnorm_linear", _fake_fused)
    monkeypatch.setattr(
        triton_kernels,
        "triton_sinkhorn_knopp",
        lambda logits, iters=20: mhc_mod.sinkhorn_knopp(logits, iters=iters, _force_torch=True),
    )

    with patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda _self: True)):
        pre_f, post_f, mix_f = sub.coeffs(X)
    assert hits == ["fused_coeffs"]
    assert torch.allclose(pre_f, pre_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(post_f, post_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(mix_f, mix_ref, atol=1e-5, rtol=1e-5)
