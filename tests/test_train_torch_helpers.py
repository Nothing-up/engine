"""Unit tests for top-level helpers factored out of `nothingup.kernel.train_torch`."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nothingup.kernel.train_helpers import (
    call_model_forward,
    compute_curriculum_segments,
    next_oom_micro_batch,
    run_with_oom_backoff,
)


def test_compute_curriculum_segments_without_curriculum() -> None:
    assert compute_curriculum_segments(0, 100, None) == [(0, 100)]
    assert compute_curriculum_segments(40, 100, None) == [(40, 100)]
    assert compute_curriculum_segments(100, 100, None) == []


def test_compute_curriculum_segments_clips_and_filters_phases() -> None:
    ctrl = SimpleNamespace(
        phases=[
            SimpleNamespace(start_step=0, end_step=30),
            SimpleNamespace(start_step=30, end_step=80),
            SimpleNamespace(start_step=80, end_step=150),
        ]
    )
    assert compute_curriculum_segments(50, 100, ctrl) == [(50, 80), (80, 100)]


def test_call_model_forward_records_aux_and_forwards_flags() -> None:
    seen: dict[str, object] = {}

    def fake_fwd(x, **kw):
        seen["x"] = x
        seen.update(kw)
        return ("logits", "aux-loss")

    sink: list[object] = []
    out = call_model_forward(
        fake_fwd,
        "batch",
        has_aux=True,
        aux_sink=sink,
        doc_eos_id=2,
        return_hidden=True,
        doc_meta=(None, 128, "dids", "pids"),
    )
    assert out == "logits"
    assert sink == ["aux-loss"]
    assert seen["return_hidden"] is True
    assert seen["return_aux"] is True
    assert seen["eos_id"] == 2
    assert seen["max_seqlen"] == 128


class _FakeOOMError(RuntimeError):
    pass


def test_next_oom_micro_batch_halves_cleanly() -> None:
    assert next_oom_micro_batch(131072, cur_ctx=2048, total_step_tokens=131072) == 65536
    assert next_oom_micro_batch(65536, cur_ctx=2048, total_step_tokens=131072) == 32768
    assert next_oom_micro_batch(2048, cur_ctx=2048, total_step_tokens=131072) is None


def test_run_with_oom_backoff_halves_and_recovers() -> None:
    seen_mbs: list[int] = []
    resets: list[int] = []
    updated: list[int] = []
    logs: list[str] = []

    def fake_step(mb: int) -> str:
        seen_mbs.append(mb)
        if mb > 65536:
            raise _FakeOOMError("CUDA out of memory")
        return f"ok:{mb}"

    out = run_with_oom_backoff(
        fake_step,
        cur_mb=131072,
        cur_ctx=2048,
        total_step_tokens=131072,
        step=0,
        allow_backoff=True,
        oom_types=(_FakeOOMError,),
        on_oom_reset=lambda: resets.append(1),
        on_update_mb=updated.append,
        log=logs.append,
        max_halvings=4,
    )
    assert out == "ok:65536"
    assert seen_mbs == [131072, 65536]
    assert len(resets) == 1
    assert updated == [65536]
    assert any("halving micro_batch -> 65536" in m for m in logs)


def test_run_with_oom_backoff_caps_at_max_halvings_and_respects_allow_flag() -> None:
    def always_oom(_mb: int) -> str:
        raise _FakeOOMError("CUDA out of memory")

    attempts: list[int] = []
    with pytest.raises(_FakeOOMError):
        run_with_oom_backoff(
            lambda mb: (attempts.append(mb), always_oom(mb)),
            cur_mb=131072,
            cur_ctx=2048,
            total_step_tokens=131072,
            step=0,
            allow_backoff=True,
            oom_types=(_FakeOOMError,),
            max_halvings=4,
        )
    assert attempts == [131072, 65536, 32768, 16384, 8192]

    # Mid-run non-transition step does not silently swallow OOM
    mid_attempts: list[int] = []
    with pytest.raises(_FakeOOMError):
        run_with_oom_backoff(
            lambda mb: (mid_attempts.append(mb), always_oom(mb)),
            cur_mb=65536,
            cur_ctx=2048,
            total_step_tokens=131072,
            step=42,
            allow_backoff=False,
            oom_types=(_FakeOOMError,),
        )
    assert mid_attempts == [65536]
