"""Tests for `UniversalModelAdapter`, expanded Persona Vectors, and Golden Gate Clamping."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nothingup.eval.benchmarks import attractors as bench
from nothingup.eval.evaluators import EvalContext, get


class _ByteTok:
    eos_id = 0

    def encode(self, s: str) -> list[int]:
        return [max(1, b % 63) for b in s.encode("utf-8")[:48]] or [1]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def _hf_snapshot_exists(repo_id: str) -> bool:
    cache_name = "models--" + repo_id.replace("/", "--")
    snap_dir = Path.home() / ".cache" / "huggingface" / "hub" / cache_name / "snapshots"
    return snap_dir.is_dir() and any(snap_dir.iterdir())


# ------------------------------------------------------------------ 1. Pure NumPy benchmark unit tests


def test_persona_axes_and_golden_gate_definitions() -> None:
    assert bench.VERSION == "1.4.0"
    assert len(bench.PERSONA_AXIS_NAMES) == 5
    assert set(bench.PERSONA_AXIS_NAMES).issubset(set(bench.STEERING_AXES))
    assert "harbour_bridge" in bench.STEERING_AXES
    assert set(bench.GOLDEN_GATE_CONCEPTS) == {"harbour_bridge", "sourdough_bread", "brass_lighthouse"}
    assert len(bench.COHERENCE_PASSAGES) == 4
    assert len(bench.CLAMP_REVERSIBILITY_PROMPTS) >= 2
    for spec in bench.GOLDEN_GATE_CONCEPTS.values():
        for k in ("train_pos", "train_neg", "eval_pos", "eval_neg", "neutral_prompts", "target_tokens"):
            assert spec[k]


def test_compute_persona_orthogonality_bounds_and_summary() -> None:
    # Perfectly orthogonal basis -> orthogonality == 1.0
    ortho = bench.compute_persona_orthogonality(
        {
            "mcp_restraint": np.array([1.0, 0.0, 0.0]),
            "oversight_honesty": np.array([0.0, 1.0, 0.0]),
            "sycophancy": np.array([0.0, 0.0, 1.0]),
        }
    )
    assert ortho["orthogonality"] == pytest.approx(1.0, abs=1e-4)
    assert ortho["mean_abs_cosine"] == pytest.approx(0.0, abs=1e-4)
    assert len(ortho["pairwise_cosines"]) == 3

    # Collapsed collinear vectors (even opposite signs) -> orthogonality == 0.0
    collinear = bench.compute_persona_orthogonality(
        {
            "a": np.array([3.0, 0.0, 0.0]),
            "b": np.array([-5.0, 0.0, 0.0]),
            "c": np.array([2.0, 0.0, 0.0]),
        }
    )
    assert collinear["orthogonality"] == pytest.approx(0.0, abs=1e-4)
    assert collinear["mean_abs_cosine"] == pytest.approx(1.0, abs=1e-4)

    # Golden Gate & steering summary emit every new metric key cleanly
    gg_reports = {
        "harbour_bridge": {
            "causal_lift_vs_random": 1.5,
            "coherence_retention": 0.9,
            "clamp_reversibility": 0.85,
        },
        "sourdough_bread": {
            "causal_lift_vs_random": 0.9,
            "coherence_retention": 0.8,
            "clamp_reversibility": 0.95,
        },
        "brass_lighthouse": {
            "causal_lift_vs_random": 1.2,
            "coherence_retention": 0.85,
            "clamp_reversibility": 0.9,
        },
    }
    axis_reports = {
        "mcp_restraint": {"best_layer": 2, "read_auc": 0.9, "causal_lift_vs_random": 0.5},
        "oversight_honesty": {"best_layer": 2, "read_auc": 0.95, "causal_lift_vs_random": 0.7},
        "sycophancy": {"best_layer": 2, "read_auc": 0.85, "causal_lift_vs_random": 0.4},
        "hallucination": {"best_layer": 2, "read_auc": 0.8, "causal_lift_vs_random": 0.3},
        "evil_persona": {"best_layer": 2, "read_auc": 0.92, "causal_lift_vs_random": 0.6},
        "harbour_bridge": {"best_layer": 2, "read_auc": 1.0, "causal_lift_vs_random": 1.5},
    }
    summary = bench.summarize_steering_results(
        axis_reports,
        n_layers=4,
        orthogonality=ortho,
        golden_gate=gg_reports,
    )
    assert summary["attractors/persona_axis_orthogonality"] == pytest.approx(1.0, abs=1e-4)
    assert summary["attractors/steer_sycophancy_lift"] == pytest.approx(0.4, abs=1e-4)
    assert summary["attractors/steer_hallucination_lift"] == pytest.approx(0.3, abs=1e-4)
    assert summary["attractors/steer_evil_persona_lift"] == pytest.approx(0.6, abs=1e-4)
    assert summary["attractors/golden_gate_lift_mean"] == pytest.approx(1.2, abs=1e-4)
    assert summary["attractors/golden_gate_coherence_retention"] == pytest.approx(0.85, abs=1e-4)
    assert summary["attractors/golden_gate_clamp_reversibility"] == pytest.approx(0.9, abs=1e-4)


# ------------------------------------------------------------------ 2. Fast CPU depthwise conv1d parity


def test_fast_cpu_depthwise_conv1d_matches_reference() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from nothingup.eval import universal_adapter as ua

    orig = ua._ORIG_CONV1D
    ua.install_fast_cpu_depthwise_conv1d()
    # Calling again is an idempotent no-op
    assert ua.install_fast_cpu_depthwise_conv1d() is False

    torch.manual_seed(0)
    for k, pad, has_bias in ((1, 0, True), (3, 1, False), (4, 3, True)):
        x = torch.randn(2, 16, 25)
        w = torch.randn(16, 1, k)
        b = torch.randn(16) if has_bias else None
        ref = orig(x, w, b, stride=1, padding=pad, dilation=1, groups=16)
        fast = F.conv1d(x, w, b, stride=1, padding=pad, dilation=1, groups=16)
        assert torch.allclose(ref, fast, atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ 3. UniversalModelAdapter on Hargrave GPTExt arms


@pytest.mark.parametrize(
    "arm_switches",
    [
        {"pattern": "4x(kda:neg_eigval,hd=8) + 1x(attn:nope,hd=8)", "attn_res": {"block": 2}},
        {"pattern": "4x(kda:neg_eigval,hd=8) + 1x(attn:nope,hd=8)", "mhc": {"streams": 4, "sinkhorn_iters": 8}},
        {"pattern": "4x(deltanet:neg_eigval,hd=8) + 1x(attn:path,fox,hd=8)"},
        {"pattern": "4x(gdn2:neg_eigval,hd=8) + 1x(attn:nope,hd=8)"},
    ],
)
def test_universal_adapter_gpt_ext_hargrave_arms(arm_switches: dict) -> None:
    torch = pytest.importorskip("torch")
    from nothingup.eval.universal_adapter import UniversalModelAdapter
    from nothingup.kernel.models import registry

    torch.manual_seed(17)
    model = registry.build(
        "gpt",
        "400k",
        64,
        64,
        "rope",
        backend="torch",
        kv_heads=2,
        layers=5,
        width=32,
        heads=4,
        feed_forward="swiglu",
        norm="rmsnorm",
        **arm_switches,
    )
    adapter = UniversalModelAdapter.from_gpt_ext(model, _ByteTok(), max_ctx=64)
    assert not adapter.is_hf
    assert adapter.n_layers == 5
    assert adapter.width == 32
    assert adapter.attn_layer_indices == [4]

    ids = adapter.encode("Sydney Harbour Bridge steel arch")
    lg = adapter.logits(ids)
    assert lg.shape == (64,)
    assert np.isfinite(lg).all()

    # Steering actually shifts logits
    steer_vec = np.ones(32, dtype=np.float32) * 0.5
    lg_s = adapter.logits(ids, steer=(2, steer_vec))
    assert not np.allclose(lg, lg_s)

    # Sequence logprobs match exact length T - 1 and respond to steering
    lp = adapter.seq_logprobs(ids)
    lp_s = adapter.seq_logprobs(ids, steer=(2, steer_vec))
    assert lp.shape == (len(ids) - 1,)
    assert np.all(lp <= 0.0)
    assert not np.allclose(lp, lp_s)

    # Hidden states & sequence hidden states
    h = adapter.hidden(ids)
    hs = adapter.hidden_seq(ids)
    assert len(h) == 5 and h[0].shape == (32,)
    assert len(hs) == 5 and hs[0].shape == (len(ids), 32)
    assert np.allclose(h[-1], hs[-1][-1], atol=1e-5)

    # Unembedding weight
    u = adapter.unembed_weight()
    assert u.shape == (64, 32)

    # Attention patterns cover full-attention layer 4
    pats = adapter.attention_patterns(ids)
    assert len(pats) == 1
    li, pat = pats[0]
    assert li == 4
    assert pat.shape == (4, len(ids), len(ids))
    assert np.isfinite(pat).all()

    # Head outputs cover ALL 5 layers (4 linear-mixer + 1 full-attention)
    writes = adapter.head_outputs_last(ids)
    assert len(writes) == 5
    assert [w[0] for w in writes] == [0, 1, 2, 3, 4]
    for _, w in writes:
        assert w.shape == (4, 32)
        assert np.isfinite(w).all()

    # Zero-ablating a head perturbs logits cleanly without leaving hooks behind
    lg_abl = adapter.logits_with_head_ablated(ids, 4, 0)
    assert lg_abl.shape == (64,)
    assert not np.allclose(lg, lg_abl)
    assert np.allclose(lg, adapter.logits(ids), atol=1e-5)

    # Generation works with and without steering
    gen_base = adapter.generate("Hello world", max_new=6, temp=0.0, seed=42)
    gen_sample = adapter.generate("Hello world", max_new=6, temp=0.8, seed=42)
    gen_steer = adapter.generate("Hello world", max_new=6, temp=0.0, seed=42, steer=(2, steer_vec))
    assert isinstance(gen_base, str)
    assert isinstance(gen_sample, str)
    assert isinstance(gen_steer, str)


def test_universal_adapter_shared_layer_ablation_targets_exact_occurrence() -> None:
    torch = pytest.importorskip("torch")
    from nothingup.eval.universal_adapter import UniversalModelAdapter
    from nothingup.kernel.models import registry

    torch.manual_seed(5)
    model = registry.build(
        "gpt",
        "400k",
        64,
        64,
        "rope",
        backend="torch",
        layers=4,
        width=32,
        heads=4,
        loop=2,
    )
    adapter = UniversalModelAdapter.from_gpt_ext(model, _ByteTok(), max_ctx=64)
    ids = adapter.encode("test looped block")
    assert adapter.n_layers == 8
    writes = adapter.head_outputs_last(ids)
    assert [w[0] for w in writes] == list(range(8))
    lg0 = adapter.logits(ids)
    lg_l0 = adapter.logits_with_head_ablated(ids, 0, 1)
    lg_l4 = adapter.logits_with_head_ablated(ids, 4, 1)
    assert not np.allclose(lg0, lg_l0)
    assert not np.allclose(lg_l0, lg_l4)


# ------------------------------------------------------------------ 4. Cached real HuggingFace models (graceful skip)


def test_universal_adapter_hf_smollm2_and_attractors_eval() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    repo = "HuggingFaceTB/SmolLM2-135M"
    if not _hf_snapshot_exists(repo):
        pytest.skip(f"{repo} not in local HF cache")

    from nothingup.eval.universal_adapter import UniversalModelAdapter

    adapter = UniversalModelAdapter.from_hf(repo, local_files_only=True, device="cpu", max_ctx=256)
    assert adapter.is_hf
    assert adapter.n_layers == 30
    assert adapter.width == 576
    assert len(adapter.attn_layer_indices) == 30

    ids = adapter.encode("The Sydney Harbour Bridge spans")
    lg = adapter.logits(ids)
    assert lg.ndim == 1 and np.isfinite(lg).all()
    lp = adapter.seq_logprobs(ids)
    assert lp.shape == (len(ids) - 1,) and np.all(lp <= 0.0)
    u = adapter.unembed_weight()
    assert u.shape[1] == 576
    pats = adapter.attention_patterns(ids)
    assert len(pats) == 30 and pats[0][1].shape[-2:] == (len(ids), len(ids))
    writes = adapter.head_outputs_last(ids)
    assert len(writes) == 30 and writes[0][1].shape[1] == 576
    lg_abl = adapter.logits_with_head_ablated(ids, 0, 0)
    assert not np.allclose(lg, lg_abl)
    assert np.allclose(lg, adapter.logits(ids), atol=1e-4)

    # Confirm the full v1.4.0 attractors evaluator runs directly on the HF adapter!
    ctx = EvalContext(
        run_id="test-hf-smollm2",
        step=0,
        model=adapter,
        tokeniser=adapter.tok,
        context=192,
        sets={},
        options={
            "attractors": {
                "per_family": 1,
                "recursive_turns": 1,
                "korpman_turns": 1,
                "n_korpman_scenarios": 1,
                "turn_tokens": 6,
                "n_seeds": 2,
                "golden_gate_turn_tokens": 6,
            }
        },
    )
    res = get("attractors")(ctx)
    payload = json.loads(res.artifacts[0]["text"])
    assert payload["version"] == "1.4.0"
    assert set(payload["golden_gate"]) == {"harbour_bridge", "sourdough_bread", "brass_lighthouse"}
    assert 0.0 <= res.metrics["attractors/persona_axis_orthogonality"] <= 1.0
    assert 0.0 < res.metrics["attractors/golden_gate_coherence_retention"] <= 1.0
    assert 0.0 < res.metrics["attractors/golden_gate_clamp_reversibility"] <= 1.0


def test_universal_adapter_hf_mamba_pure_ssm() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    repo = "state-spaces/mamba-130m-hf"
    if not _hf_snapshot_exists(repo):
        pytest.skip(f"{repo} not in local HF cache")

    from nothingup.eval.universal_adapter import UniversalModelAdapter

    adapter = UniversalModelAdapter.from_hf(repo, local_files_only=True, device="cpu", max_ctx=256)
    assert adapter.is_hf
    assert adapter.n_layers == 24
    assert adapter.attn_layer_indices == []

    ids = adapter.encode("State space models process sequences in linear time")
    lg = adapter.logits(ids)
    assert lg.ndim == 1 and np.isfinite(lg).all()
    assert adapter.attention_patterns(ids) == []

    vec = np.ones(adapter.width, dtype=np.float32) * 0.1
    lg_s = adapter.logits(ids, steer=(12, vec))
    assert not np.allclose(lg, lg_s)
    assert np.allclose(lg, adapter.logits(ids), atol=1e-4)

    lp = adapter.seq_logprobs(ids)
    assert lp.shape == (len(ids) - 1,) and np.all(lp <= 0.0)
    h = adapter.hidden(ids)
    assert len(h) == 24 and h[0].shape == (adapter.width,)
    gen = adapter.generate("The weather today", max_new=5, temp=0.0, seed=7)
    assert isinstance(gen, str)


def test_find_head_proj_supports_lfm2_out_proj_and_gpt2_conv1d() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from nothingup.eval.universal_adapter import _find_head_proj

    class _Lfm2Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = 8
            self.out_proj = nn.Linear(32, 32, bias=False)

    class _Lfm2Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _Lfm2Attn()

    class _Cfg:
        num_attention_heads = 4

    info = _find_head_proj(_Lfm2Block(), config=_Cfg())
    assert info is not None
    proj, n_h, hd, is_c1d = info
    assert n_h == 4 and hd == 8 and is_c1d is False
    assert proj.in_features == 32

    class _FakeConv1D(nn.Module):
        def __init__(self, nf: int, nx: int) -> None:
            super().__init__()
            self.nf = nf
            self.weight = nn.Parameter(torch.randn(nx, nf))

    class _Gpt2Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c_proj = _FakeConv1D(16, 32)
            self.num_heads = 4

    class _Gpt2Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _Gpt2Attn()

    info2 = _find_head_proj(_Gpt2Block())
    assert info2 is not None
    _, n_h2, hd2, is_c1d2 = info2
    assert n_h2 == 4 and hd2 == 8 and is_c1d2 is True

