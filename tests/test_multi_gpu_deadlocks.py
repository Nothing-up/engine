"""Regression tests for 4-GPU NCCL deadlocks caught by the 4x RTX 5090 canary:

1. `RollingMegashardStream` + `PrefetchedLoader` background thread must NEVER call `barrier_fn()`
   (NCCL `dist.barrier()`) after `__init__`, and must coordinate super-block download/eviction via
   atomic cache-dir markers across ranks with error propagation.
2. `Zero1ShardedOptimizer.arm_backward_hooks()` must launch `dist.reduce` in strict deterministic
   bucket order regardless of autograd completion order, and flush any buckets containing unused
   parameters in `_finish_overlap_grads()`.
"""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nothingup.kernel import distributed, megashards, object_store  # noqa: E402


def test_rolling_stream_prefetched_loader_never_calls_barrier_after_init(tmp_path: Path) -> None:
    """Multi-rank RollingMegashardStream under PrefetchedLoader must transition across super-blocks
    without calling `barrier_fn` from the prefetch background thread."""
    remote_root = tmp_path / "remote"
    pack_dir = remote_root / "pack"
    # Build 4 small shards (2 super-blocks of 2 shards each) so we cross a super-block boundary + eviction
    items = [
        (f"book_{i}", np.arange(1, 200, dtype=np.uint16), {"bucket": "code", "family": "code", "bytes": 400})
        for i in range(8)
    ]
    megashards.pack_arrays(
        items,
        pack_dir,
        tokeniser_id="tok-test",
        vocab_size=1024,
        eos_id=0,
        shard_tokens=300,
    )
    store = object_store.open_store(f"file://{remote_root}")
    cache_dir = tmp_path / "cache"

    world_size = 4
    init_barrier = threading.Barrier(world_size)
    in_training = threading.Event()
    barrier_after_init_calls: list[int] = []

    def make_barrier(rank: int):
        def _b():
            if in_training.is_set():
                barrier_after_init_calls.append(rank)
                raise AssertionError(f"rank {rank} called barrier_fn() during training/prefetch!")
            init_barrier.wait(timeout=10.0)

        return _b

    streams: list[megashards.RollingMegashardStream | None] = [None] * world_size
    init_errs: list[BaseException] = []

    def _init_rank(r: int) -> None:
        try:
            streams[r] = megashards.RollingMegashardStream(
                store,
                "pack",
                cache_dir,
                seed=42,
                batch_tokens=64,  # 8 windows of ctx=8 => 2 rows per rank on world_size=4
                context=8,
                passes=1,
                super_block_shards=2,
                rank=r,
                world_size=world_size,
                barrier_fn=make_barrier(r),
            )
        except BaseException as exc:  # noqa: BLE001
            init_errs.append(exc)

    init_threads = [threading.Thread(target=_init_rank, args=(r,)) for r in range(world_size)]
    for t in init_threads:
        t.start()
    for t in init_threads:
        t.join(timeout=15.0)
    assert not init_errs, f"init errors: {init_errs}"
    assert all(s is not None for s in streams)
    assert streams[0].num_blocks >= 2
    assert streams[0].total_steps >= 4

    in_training.set()
    per_rank_steps: list[list[int]] = [[] for _ in range(world_size)]
    run_errs: list[BaseException] = []

    def _run_rank(r: int) -> None:
        try:
            st = streams[r]
            assert st is not None
            for batch, _tokens in megashards.PrefetchedLoader(st, 0, device=None, prefetch=2):
                per_rank_steps[r].append(batch.step)
        except BaseException as exc:  # noqa: BLE001
            run_errs.append(exc)

    run_threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(world_size)]
    for t in run_threads:
        t.start()
    for t in run_threads:
        t.join(timeout=20.0)

    assert not run_errs, f"prefetch errors: {run_errs}"
    assert not barrier_after_init_calls, "RollingMegashardStream must never call NCCL barrier after __init__"
    expected = list(range(streams[0].total_steps))
    for r in range(world_size):
        assert per_rank_steps[r] == expected


def test_rolling_stream_propagates_rank0_download_error(tmp_path: Path) -> None:
    """If Rank 0 fails downloading a super-block, non-zero ranks must raise promptly instead of hanging."""
    remote_root = tmp_path / "remote"
    pack_dir = remote_root / "pack"
    megashards.pack_arrays(
        [("b0", np.arange(1, 300, dtype=np.uint16), {"bucket": "code", "family": "code", "bytes": 600})],
        pack_dir,
        tokeniser_id="tok-test",
        vocab_size=1024,
        eos_id=0,
        shard_tokens=300,
    )
    store = object_store.open_store(f"file://{remote_root}")
    cache_dir = tmp_path / "cache"
    init_barrier = threading.Barrier(2)

    streams: list[megashards.RollingMegashardStream | None] = [None, None]

    def _init(r: int):
        streams[r] = megashards.RollingMegashardStream(
            store,
            "pack",
            cache_dir,
            seed=7,
            batch_tokens=32,
            context=8,
            passes=1,
            super_block_shards=1,
            rank=r,
            world_size=2,
            barrier_fn=lambda: init_barrier.wait(timeout=10.0),
        )

    ths = [threading.Thread(target=_init, args=(r,)) for r in range(2)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=10.0)

    # Corrupt remote shard after init so Rank 0's download fails
    for shard in pack_dir.glob("shard-*.bin"):
        shard.unlink()

    errs: dict[int, BaseException] = {}

    def _fetch(r: int):
        try:
            assert streams[r] is not None
            streams[r].batch(0)
        except BaseException as exc:  # noqa: BLE001
            errs[r] = exc

    fths = [threading.Thread(target=_fetch, args=(r,)) for r in range(2)]
    for t in fths:
        t.start()
    for t in fths:
        t.join(timeout=10.0)

    assert 0 in errs and 1 in errs
    assert isinstance(errs[1], RuntimeError)
    assert "Rank 0 failed downloading" in str(errs[1])


def test_zero1_overlap_launches_reduces_in_strict_bucket_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero1ShardedOptimizer.arm_backward_hooks must launch dist.reduce in strict bucket order
    0..B-1 even if later buckets finish backward first or an earlier bucket has an unused param."""
    p0 = torch.nn.Parameter(torch.randn(4, 4))
    p1 = torch.nn.Parameter(torch.randn(4, 4))
    p2 = torch.nn.Parameter(torch.randn(4, 4))
    p3 = torch.nn.Parameter(torch.randn(4, 4))
    params = {"layers.0.w": p0, "layers.1.w": p1, "layers.2.w": p2, "layers.3.w": p3}
    ctx = distributed.DistContext(rank=0, local_rank=0, world_size=2, backend="gloo")
    z1 = distributed.Zero1ShardedOptimizer(params, ctx)

    reduce_dsts: list[int] = []

    def fake_reduce(tensor, dst, op=None, async_op=False):
        reduce_dsts.append(int(dst))
        w = MagicMock()
        w.wait = MagicMock()
        return w

    monkeypatch.setattr(torch.distributed, "reduce", fake_reduce)

    z1.arm_backward_hooks()
    # Backward ONLY through owner-1 parameters first (leaving owner-0 bucket incomplete!)
    owner1_keys = z1.rank_keys[1]
    loss = sum((params[k] * params[k]).sum() for k in owner1_keys)
    loss.backward()
    # Bucket 0 (owner=0) is NOT ready yet, so bucket 1 (owner=1) MUST NOT have launched out of order!
    assert reduce_dsts == []
    assert z1.has_overlap_handles()

    # Now finish without owner-0 ever getting grads: _finish_overlap_grads must flush in strict order [0, 1]
    owned = z1._finish_overlap_grads()
    assert owned is not None
    assert reduce_dsts == [0, 1]


@pytest.mark.parametrize(("device", "pinned"), [("cuda", []), ("cuda:2", [torch.device("cuda:2")])])
def test_prefetch_thread_pins_only_an_indexed_gpu(monkeypatch, device: str, pinned: list) -> None:
    """A one-GPU run's device is plain "cuda", which `torch.cuda.set_device` refuses: the thread must not pass it on."""
    calls: list = []

    def set_device(d) -> None:
        if torch.device(d).index is None:
            raise ValueError(f"Expected a torch.device with a specified index or an integer, but got:{d}")
        calls.append(d)

    class Empty:
        def iter_from(self, _step):
            return iter(())

    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    assert list(megashards.PrefetchedLoader(Empty(), 0, device=torch.device(device))) == []
    assert calls == pinned
