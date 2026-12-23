"""Workstream 3 tests: AsyncCheckpointWriter immutability/error propagation and ShardPrefetcher parity."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nothingup.kernel import megashards  # noqa: E402
from nothingup.kernel.async_ckpt import AsyncCheckpointWriter  # noqa: E402
from nothingup.kernel.object_store import LocalObjectStore  # noqa: E402


def test_async_ckpt_snapshots_immutably_before_background_write():
    started = threading.Event()
    release = threading.Event()
    saved_value: list[float] = []

    def slow_save(snap):
        started.set()
        release.wait(timeout=5.0)
        saved_value.append(float(snap["w"].sum().item()))
        return "ok"

    w = torch.ones((4, 4), dtype=torch.bfloat16)
    with AsyncCheckpointWriter() as writer:
        writer.submit(slow_save, {"w": w})
        # Mutate the live model tensor immediately after submit()!
        w.fill_(99.0)
        assert started.wait(timeout=2.0)
        release.set()

    assert saved_value == [16.0], "background save must capture pre-mutation tensor values"


def test_async_ckpt_surfaces_background_exceptions_on_flush_and_next_submit():
    def boom(_snap):
        raise OSError("disk full")

    writer = AsyncCheckpointWriter()
    writer.submit(boom, {"w": torch.zeros(2)})
    with pytest.raises(OSError, match="disk full"):
        writer.flush()

    # Also surfaces on the next submit() when caller did not flush first
    writer.submit(boom, {"w": torch.zeros(2)})
    time.sleep(0.05)
    with pytest.raises(OSError, match="disk full"):
        writer.submit(lambda _snap: "ok", {"w": torch.zeros(2)})


def test_shard_prefetcher_bit_identical_and_clean_shutdown(tmp_path: Path):
    pack_dir = tmp_path / "pack"
    items = [
        (f"book-{i}", np.arange(i * 100, i * 100 + 80, dtype=np.int32), {"bucket": "en", "family": "prose"})
        for i in range(6)
    ]
    megashards.pack_arrays(
        items,
        pack_dir,
        tokeniser_id="tiny",
        vocab_size=2048,
        eos_id=0,
        shard_tokens=90,
        write_span_sidecars=True,
    )
    remote = LocalObjectStore(str(pack_dir))

    # Prefetched RollingMegashardStream
    cache_a = tmp_path / "cache_prefetch"
    st_prefetch = megashards.RollingMegashardStream(
        remote, "", cache_a, seed=42, batch_tokens=32, context=16, passes=1, super_block_shards=1
    )
    # Synchronous baseline (prefetcher disabled)
    cache_b = tmp_path / "cache_sync"
    st_sync = megashards.RollingMegashardStream(
        remote, "", cache_b, seed=42, batch_tokens=32, context=16, passes=1, super_block_shards=1
    )
    assert st_sync._shard_prefetcher is not None
    sync_pf = st_sync._shard_prefetcher
    st_sync._shard_prefetcher = None
    sync_pf.close()

    assert st_prefetch.total_steps == st_sync.total_steps
    assert st_prefetch.total_steps > 0
    for step in range(st_prefetch.total_steps):
        ba = st_prefetch.batch(step)
        bb = st_sync.batch(step)
        np.testing.assert_array_equal(ba.tokens, bb.tokens)
        np.testing.assert_array_equal(ba.book_index, bb.book_index)

    pf = st_prefetch._shard_prefetcher
    st_prefetch.close()
    st_sync.close()
    assert pf is not None and not pf.is_alive()


def test_shard_prefetcher_surfaces_fetch_errors():
    def bad_fetch(_item):
        raise RuntimeError("blob 503")

    pf = megashards.ShardPrefetcher(bad_fetch)
    pf.submit(1)
    with pytest.raises(RuntimeError, match="blob 503"):
        pf.wait(1)
    pf.close()
    assert not pf.is_alive()
