"""Unit tests for Ostrom Charter v3.5.2 Final Pre-Leg-2 Audit — Track A (kernel, online KD, RLVR)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nothingup.kernel.spec import RunSpec


def _minimal_spec_doc(**optim_overrides) -> dict:
    return {
        "name": "ostrom-final-audit-track-a-test",
        "seed": 42,
        "model": {
            "family": "gpt",
            "preset": "400k",
            "context": 512,
            "positions": "rope",
            "layers": 2,
            "width": 64,
            "heads": 4,
            "head_dim": 16,
            "feed_forward": "swiglu",
        },
        "data": {
            "megashards": "dummy/megashards",
        },
        "optim": {
            "name": "adamw",
            "lr": 1e-4,
            "batch_tokens": 512,
            **optim_overrides,
        },
        "checkpoint": {"every_steps": 10},
    }


# ---------------------------------------------------------------------------
# Gap 1: rl_runner think-cap preservation (0-token Tier-0) & max_new default
# ---------------------------------------------------------------------------


def test_rl_runner_resolve_item_think_cap_preserves_zero() -> None:
    from nothingup.kernel import rl_runner

    cfg = SimpleNamespace(max_think_tokens=768)
    rl = {"max_think_tokens": 768}

    assert rl_runner.resolve_item_think_cap({"max_think_tokens": 0}, cfg, rl) == 0
    assert rl_runner.resolve_item_think_cap({"max_think_tokens": 512}, cfg, rl) == 512
    assert rl_runner.resolve_item_think_cap({"max_think_tokens": 768}, cfg, rl) == 768
    assert rl_runner.resolve_item_think_cap({"max_think_tokens": None}, cfg, rl) == 768
    assert rl_runner.resolve_item_think_cap({}, cfg, rl) == 768
    assert rl_runner.resolve_item_think_cap({"max_think_tokens": -1}, cfg, rl) == 768
    assert rl_runner.resolve_item_think_cap({}, cfg, {}) is None
    assert rl_runner.resolve_item_think_cap({"max_think_tokens": 0}, cfg, {}) == 0


def test_rl_runner_resolve_rl_max_new_respects_think_budget() -> None:
    from nothingup.kernel import rl_runner

    assert rl_runner.resolve_rl_max_new(8192, {"max_completion_tokens": None, "max_think_tokens": 768}) == 1024
    assert rl_runner.resolve_rl_max_new(8192, {"max_think_tokens": 512}) == 768
    assert rl_runner.resolve_rl_max_new(8192, {"max_think_tokens": 0}) == 256
    assert rl_runner.resolve_rl_max_new(8192, {"max_think_tokens": None}) == 356
    assert rl_runner.resolve_rl_max_new(8192, {"max_completion_tokens": 384, "max_think_tokens": 768}) == 384
    assert rl_runner.resolve_rl_max_new(512, {"max_completion_tokens": 384, "max_think_tokens": 768}) == 256
    assert rl_runner.resolve_rl_max_new(1024, {"max_think_tokens": 768}) == 512


# ---------------------------------------------------------------------------
# Gap 2: Spec acceptance & OnlineHFTeacher remap_im_end_to_student_end
# ---------------------------------------------------------------------------


def test_spec_accepts_remap_im_end_on_online_and_offline_distill() -> None:
    online_doc = _minimal_spec_doc(
        distill_online={
            "teacher_model": "allenai/Olmo-3-1025-7B",
            "k": 64,
            "alpha": 0.5,
            "remap_im_end_to_student_end": True,
            "teacher_im_end_id": 100265,
        }
    )
    online_spec = RunSpec.from_dict(online_doc)
    online_spec.check_backend("torch")
    assert online_spec.optim.distill_online is not None
    assert online_spec.optim.distill_online.remap_im_end_to_student_end is True
    assert online_spec.optim.distill_online.teacher_im_end_id == 100265

    offline_doc = _minimal_spec_doc(
        distill_topk={
            "path": "dummy/topk",
            "alpha": 0.5,
            "remap_im_end_to_student_end": True,
            "teacher_im_end_id": 100265,
        }
    )
    offline_spec = RunSpec.from_dict(offline_doc)
    offline_spec.check_backend("torch")
    assert offline_spec.optim.distill_topk is not None
    assert offline_spec.optim.distill_topk.remap_im_end_to_student_end is True
    assert offline_spec.optim.distill_topk.teacher_im_end_id == 100265


def test_online_hf_teacher_remaps_and_merges_im_end_stop_mass() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from nothingup.kernel import distill

    vocab = 100290
    im_end_id = 100265
    student_end_id = 100283

    class _DummyTokenizer:
        def __init__(self, end_ids: list[int]):
            self._end_ids = end_ids
            self.eos_id = 100257

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == "<end>":
                return list(self._end_ids)
            return [1]

    class _ScriptedTeacher(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(vocab_size=vocab)
            self._dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
            B, T = input_ids.shape
            logits = torch.full((B, T, vocab), -20.0, dtype=torch.float32, device=input_ids.device)
            # Row 0, pos 0: ONLY im_end_id (100265) is hot -> pure remap onto 100283
            logits[0, 0, im_end_id] = 5.0
            logits[0, 0, 10] = 3.0
            logits[0, 0, 11] = 2.0
            logits[0, 0, 12] = 1.0
            # Row 0, pos 1: BOTH im_end_id (100265) and student_end_id (100283) -> logaddexp merge
            logits[0, 1, im_end_id] = 4.0
            logits[0, 1, student_end_id] = 3.5
            logits[0, 1, 10] = 1.0
            logits[0, 1, 11] = 0.5
            return logits

    inp = torch.zeros((1, 2), dtype=torch.long)
    tok = _DummyTokenizer([student_end_id])

    # Baseline expected log-probs from raw scripted logits
    raw_logits = _ScriptedTeacher()(inp)
    raw_lp = F.log_softmax(raw_logits, dim=-1)
    expected_pos0_end = float(raw_lp[0, 0, im_end_id].item())
    expected_pos1_merged = float(
        torch.logaddexp(raw_lp[0, 1, im_end_id], raw_lp[0, 1, student_end_id]).item()
    )

    # Disabled (default): 100265 stays untouched
    t_off = distill.OnlineHFTeacher(
        _ScriptedTeacher(),
        device=torch.device("cpu"),
        k=4,
        dtype="fp32",
        student_vocab=vocab,
        student_tokenizer=tok,
        remap_im_end_to_student_end=False,
    )
    ids_off, lp_off = t_off.topk_for_batch(inp)
    assert ids_off.dtype == torch.int32 and lp_off.dtype == torch.float16
    assert im_end_id in ids_off[0, 0].tolist()
    assert im_end_id in ids_off[0, 1].tolist()

    # Enabled: auto-resolves <end> -> 100283, remaps pos 0 and merges pos 1 via logaddexp
    t_on = distill.OnlineHFTeacher(
        _ScriptedTeacher(),
        device=torch.device("cpu"),
        k=4,
        dtype="fp32",
        student_vocab=vocab,
        student_tokenizer=tok,
        remap_im_end_to_student_end=True,
        teacher_im_end_id=im_end_id,
    )
    assert t_on.student_end_id == student_end_id
    ids_on, lp_on = t_on.topk_for_batch(inp)
    assert ids_on.dtype == torch.int32 and lp_on.dtype == torch.float16

    row0_ids = ids_on[0, 0].tolist()
    assert im_end_id not in row0_ids
    assert student_end_id in row0_ids
    pos0_end_idx = row0_ids.index(student_end_id)
    assert abs(float(lp_on[0, 0, pos0_end_idx].item()) - expected_pos0_end) < 1e-2

    row1_ids = ids_on[0, 1].tolist()
    assert im_end_id not in row1_ids
    assert row1_ids.count(student_end_id) == 1
    pos1_end_idx = row1_ids.index(student_end_id)
    assert abs(float(lp_on[0, 1, pos1_end_idx].item()) - expected_pos1_merged) < 1e-2

    # Multi-token <end> without explicit student_end_id safely skips remapping
    tok_multi = _DummyTokenizer([99, 100])
    t_multi = distill.OnlineHFTeacher(
        _ScriptedTeacher(),
        device=torch.device("cpu"),
        k=4,
        dtype="fp32",
        student_vocab=vocab,
        student_tokenizer=tok_multi,
        remap_im_end_to_student_end=True,
    )
    assert t_multi.student_end_id is None
    ids_multi, _ = t_multi.topk_for_batch(inp)
    assert im_end_id in ids_multi[0, 0].tolist()


# ---------------------------------------------------------------------------
# Gap 3: train_torch mhc_routing_lr_scale + deltanet_decay_lr_scale
# ---------------------------------------------------------------------------


def test_train_torch_lr_scale_overrides_mhc_and_deltanet() -> None:
    torch = pytest.importorskip("torch")

    from nothingup.kernel import train_torch
    from nothingup.kernel.models import components
    from nothingup.kernel.models.gpt_torch_ext import GPTExt

    # Unit check on synthetic key set including all predicate forms
    master_synth = {
        "layers.0.mhc1.proj.weight": torch.zeros(1),
        "layers.0.mhc2.b_mix": torch.zeros(1),
        "layers.0.mhc.gate": torch.zeros(1),
        "layers.0.mhc_router.weight": torch.zeros(1),
        "mhc_global_bias": torch.zeros(1),
        "layers.0.attn.A_log": torch.zeros(1),
        "layers.0.attn.dt_bias": torch.zeros(1),
        "layers.0.attn.qkv.weight": torch.zeros(1),
        "layers.0.mlp.w1.weight": torch.zeros(1),
    }
    mup_scales = {"layers.0.mhc1.proj.weight": 0.5, "layers.0.attn.qkv.weight": 1.0}
    logs: list[str] = []
    train_torch.apply_lr_scale_overrides(
        master_synth,
        mup_scales,
        {"mhc_routing_lr_scale": 0.20, "deltanet_decay_lr_scale": 0.25},
        log=logs.append,
    )
    assert mup_scales["layers.0.mhc1.proj.weight"] == pytest.approx(0.10)  # 0.5 * 0.20
    assert mup_scales["layers.0.mhc2.b_mix"] == pytest.approx(0.20)
    assert mup_scales["layers.0.mhc.gate"] == pytest.approx(0.20)
    assert mup_scales["layers.0.mhc_router.weight"] == pytest.approx(0.20)
    assert mup_scales["mhc_global_bias"] == pytest.approx(0.20)
    assert mup_scales["layers.0.attn.A_log"] == pytest.approx(0.25)
    assert mup_scales["layers.0.attn.dt_bias"] == pytest.approx(0.25)
    assert mup_scales["layers.0.attn.qkv.weight"] == pytest.approx(1.0)
    assert "layers.0.mlp.w1.weight" not in mup_scales
    assert len(logs) == 2

    # Integration check on a real tiny Synthesis GPTExt with mHC enabled
    ext = components.ext_switches(
        {
            "layers": 2,
            "width": 64,
            "positions": "rope",
            "feed_forward": "swiglu",
            "heads": 4,
            "kv_heads": 2,
            "loop": 1,
            "mhc": {"streams": 2, "sinkhorn_iters": 4},
        }
    )
    cfg = SimpleNamespace(
        vocab=128,
        context=64,
        layers=2,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        norm="rmsnorm",
        positions="rope",
        feed_forward="swiglu",
        qk_norm=True,
        value_residual=False,
        loop=1,
        ext=components.encode(ext),
    )
    model = GPTExt(cfg)
    master = {k: p.detach().float() for k, p in model.named_parameters()}
    scales: dict[str, float] = {}
    train_torch.apply_lr_scale_overrides(
        master,
        scales,
        {"mhc_routing_lr_scale": 0.20, "deltanet_decay_lr_scale": 0.25},
    )
    mhc_keys = [k for k in master if ".mhc1." in k or ".mhc2." in k]
    assert mhc_keys, "expected mHC parameters on Synthesis GPTExt"
    for k in mhc_keys:
        assert scales[k] == pytest.approx(0.20)
    for k in master:
        if k not in mhc_keys and not k.endswith((".A_log", ".dt_bias")):
            assert scales.get(k, 1.0) == pytest.approx(1.0)
