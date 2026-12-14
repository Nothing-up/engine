"""Unit tests for top-level helpers factored out of `nothingup.kernel.train_torch`."""

from __future__ import annotations

from types import SimpleNamespace

from nothingup.kernel.train_helpers import call_model_forward, compute_curriculum_segments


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
