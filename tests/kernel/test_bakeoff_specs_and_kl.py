"""Tests for Workstream 1: bakeoff specs, components, KernelRegistry, LayerCache & KL layout probe.

Torch-free CI safe: pure Python tests (`components`, `spec`, `execution`, `select_kl_layout`) run
without importing `torch`, while `LayerCache` and `score_layer_kl_sensitivity` tests guard with
`pytest.importorskip("torch")`.
"""

from __future__ import annotations

import pytest

from nothingup.kernel import execution, kl_layout
from nothingup.kernel.models import components
from nothingup.kernel.spec import RunSpec, UnsupportedSpec, canonical, run_id


def _base_spec() -> dict:
    return {
        "name": "bakeoff-spec-test",
        "seed": 42,
        "data": {"megashards": "/tmp/dummy", "passes": 1},
        "model": {
            "family": "gpt",
            "layers": 10,
            "width": 128,
            "heads": 4,
            "kv_heads": 2,
            "context": 64,
            "positions": "rope",
            "norm": "rmsnorm",
            "qk_norm": True,
            "feed_forward": "swiglu",
        },
        "optim": {
            "name": "adamw",
            "lr": 1e-3,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "batch_tokens": 256,
            "grad_clip": 1.0,
            "warmup_steps": 1,
            "min_lr_ratio": 0.1,
        },
        "eval": {"every_steps": 100, "evaluators": [], "sets": []},
        "checkpoint": {"every_steps": 5},
    }


def test_existing_spec_run_id_and_ext_invariance() -> None:
    base = _base_spec()
    rs = RunSpec.from_dict(base)
    rid = rs.run_id
    can = rs.canonical()
    assert components.ext_switches(base["model"]) == {}
    assert components.encode(components.ext_switches(base["model"])) == ""

    # Setting OFF default attn_forget_gate=False changes nothing in ext_switches
    with_off = dict(base["model"], attn_forget_gate=False)
    assert components.ext_switches(with_off) == {}
    assert components.encode(components.ext_switches(with_off)) == ""

    # Identical round-trip
    rs2 = RunSpec.from_dict(base)
    assert rs2.run_id == rid
    assert rs2.canonical() == can
    assert run_id(base) == rid
    assert canonical(base) == can


def test_components_new_switches_valid_and_invalid() -> None:
    ext = components.ext_switches(
        {
            "mixer": "gdn2",
            "positions": "path",
            "mhc": {"streams": 4, "sinkhorn_iters": 20, "dynamic": True},
            "attn_forget_gate": True,
            "gdn2": {"heads": 4, "head_dim": 32, "d_conv": 4, "chunk": 64, "allow_neg_eigval": True},
        }
    )
    assert components.uses_mhc(ext) is True
    assert components.uses_gdn2({"mixer": "gdn2", "layers": 4}) is True
    assert components.uses_log_linear({"mixer": "log_linear", "layers": 4}) is True
    assert components.uses_log_linear({"mixer": "log_linear_gdn", "layers": 4}) is True
    assert components.uses_path_attn({"positions": "path"}) is True
    assert components.uses_mhc({}) is False
    assert components.uses_gdn2({"mixer": "attention", "layers": 4}) is False
    assert components.uses_log_linear({"mixer": "attention", "layers": 4}) is False
    assert components.uses_path_attn({"positions": "rope"}) is False

    # mhc streams range
    with pytest.raises(ValueError, match="streams"):
        components.ext_switches({"mhc": {"streams": 9}})
    with pytest.raises(ValueError, match="positive"):
        components.ext_switches({"mhc": {"streams": 0}})

    # mhc + attn_res is now supported (Collapsed-Shelf mHC + Block AttnRes)
    combo = components.ext_switches({"mhc": {"streams": 4, "sinkhorn_iters": 20}, "attn_res": {"block": 2}})
    assert combo["mhc"]["streams"] == 4
    assert combo["attn_res"]["block"] == 2

    # mhc mutual exclusions
    for clash in (
        {"mhc": {"streams": 4}, "unet_skips": True},
        {"mhc": {"streams": 4}, "share": {"every": 2}},
        {"mhc": {"streams": 4}, "norm_place": "post"},
    ):
        with pytest.raises(ValueError, match="model\\.mhc cannot be combined"):
            components.ext_switches(clash)

    # attn_forget_gate incompatible with mla
    with pytest.raises(ValueError, match="mla"):
        components.ext_switches({"mixer": "mla", "attn_forget_gate": True})
    with pytest.raises(ValueError, match="mla"):
        components.ext_switches({"layout": [{"mixer": "mla", "attn_forget_gate": True}]})


def test_pattern_dsl_bakeoff_expressions() -> None:
    p1 = components.parse_pattern_dsl("4x(kda) + 1x(attn:path,fox,hd=128)")
    assert len(p1) == 5
    assert [e["mixer"] for e in p1] == ["kda", "kda", "kda", "kda", "attn"]
    assert p1[4]["positions"] == "path"
    assert p1[4]["attn_forget_gate"] is True
    assert p1[4]["head_dim"] == 128
    assert components.uses_path_attn({"pattern": "4x(kda) + 1x(attn:path,fox,hd=128)"}) is True

    p2 = components.parse_pattern_dsl("4x(gdn2:neg_eigval) + 1x(attn:nope)")
    assert len(p2) == 5
    assert p2[0]["mixer"] == "gdn2"
    assert p2[0]["gdn2"] == {"allow_neg_eigval": True}
    assert p2[4]["positions"] == "nope"
    assert components.uses_gdn2({"pattern": "4x(gdn2:neg_eigval) + 1x(attn:nope)", "layers": 10}) is True

    p3 = components.parse_pattern_dsl("4x(log_linear) + 1x(attn:nope)")
    assert len(p3) == 5
    assert [e["mixer"] for e in p3[:4]] == ["log_linear"] * 4
    assert p3[4]["mixer"] == "attn"
    assert components.uses_log_linear({"pattern": "4x(log_linear) + 1x(attn:nope)", "layers": 10}) is True

    # forget_gate alias flag
    p4 = components.parse_pattern_dsl("1x(attn:path,forget_gate)")
    assert p4[0]["positions"] == "path"
    assert p4[0]["attn_forget_gate"] is True


def test_spec_check_backend_torch_passes_and_mlx_rejects() -> None:
    # Valid torch specs
    s_mhc = _base_spec()
    s_mhc["model"]["mhc"] = {"streams": 4, "sinkhorn_iters": 20, "dynamic": True}
    rs_mhc = RunSpec.from_dict(s_mhc)
    rs_mhc.check_backend("torch")
    with pytest.raises(UnsupportedSpec, match="mhc"):
        rs_mhc.check_backend("mlx")

    s_gdn2 = _base_spec()
    s_gdn2["model"]["mixer"] = "gdn2"
    s_gdn2["model"]["gdn2"] = {"heads": 4, "head_dim": 32, "chunk": 64, "allow_neg_eigval": True}
    rs_gdn2 = RunSpec.from_dict(s_gdn2)
    rs_gdn2.check_backend("torch")
    with pytest.raises(UnsupportedSpec, match="gdn2"):
        rs_gdn2.check_backend("mlx")

    s_ll = _base_spec()
    s_ll["model"]["mixer"] = "log_linear"
    s_ll["model"]["log_linear"] = {"heads": 4, "kv_heads": 2, "head_dim": 32, "max_levels": 16}
    rs_ll = RunSpec.from_dict(s_ll)
    rs_ll.check_backend("torch")
    with pytest.raises(UnsupportedSpec, match="log_linear"):
        rs_ll.check_backend("mlx")

    s_path = _base_spec()
    s_path["model"]["positions"] = "path"
    s_path["model"]["attn_forget_gate"] = True
    rs_path = RunSpec.from_dict(s_path)
    rs_path.check_backend("torch")
    with pytest.raises(UnsupportedSpec, match="path"):
        rs_path.check_backend("mlx")

    # Pattern-level rejection on mlx
    s_pat = _base_spec()
    s_pat["model"]["pattern"] = "4x(gdn2:neg_eigval) + 1x(attn:path,fox)"
    rs_pat = RunSpec.from_dict(s_pat)
    rs_pat.check_backend("torch")
    with pytest.raises(UnsupportedSpec) as exc:
        rs_pat.check_backend("mlx")
    msg = str(exc.value)
    assert "gdn2" in msg
    assert "path" in msg
    assert "attn_forget_gate" in msg

    # mhc + loop > 1 rejected on torch
    s_loop = _base_spec()
    s_loop["model"]["mhc"] = {"streams": 4}
    s_loop["model"]["loop"] = 2
    with pytest.raises(UnsupportedSpec, match="loop"):
        RunSpec.from_dict(s_loop).check_backend("torch")

    # mhc streams out of range rejected on torch
    s_bad_streams = _base_spec()
    s_bad_streams["model"]["mhc"] = {"streams": 12}
    with pytest.raises(UnsupportedSpec, match="streams"):
        RunSpec.from_dict(s_bad_streams).check_backend("torch")


def test_execution_registry_has_new_bakeoff_slots() -> None:
    reg = execution.build_default_registry()
    expected = {
        "kda_rule": ("fla_chunk_kda", "delta_rule_channel_torch"),
        "attnres": ("fla_fused_attnres", "torch_attnres"),
        "mhc": ("fla_fused_hc", "triton_mhc", "torch_mhc"),
        "path_attn": ("fla_parallel_path_attn", "torch_path_attn"),
        "forgetting_attn": ("fla_parallel_forgetting_attn", "torch_forgetting_attn"),
        "log_linear_attn": ("fla_chunk_log_linear_attn", "torch_log_linear_attn"),
        "gdn2_rule": ("fla_chunk_gdn2", "torch_gdn2"),
    }
    slots = set(reg.slots())
    for slot, names in expected.items():
        assert slot in execution.KERNEL_SLOTS
        assert slot in slots
        cands = reg.candidates(slot)
        assert tuple(c.name for c in cands) == names
        assert cands[-1].is_eager_fallback is True
        assert reg.select(slot, policy="strict_eager").name == names[-1]


def test_select_kl_layout_deterministic_and_valid() -> None:
    scores = {0: 0.1, 1: 0.9, 2: 0.2, 3: 1.5, 4: 0.05, 5: 0.4, 6: 0.3, 7: 0.8}
    lay = kl_layout.select_kl_layout(
        scores,
        num_layers=8,
        num_attn=3,
        linear_mixer="gdn2",
        attn_mixer="attention",
        attn_opts={"positions": "nope"},
        linear_opts={"gdn2": {"allow_neg_eigval": True}},
        feed_forward="swiglu",
        pin_last=False,
    )
    assert len(lay) == 8
    attn_idx = [i for i, e in enumerate(lay) if e["mixer"] == "attn"]
    assert attn_idx == [1, 3, 7]
    assert all(lay[i]["positions"] == "nope" for i in attn_idx)
    assert all(lay[i]["mixer"] == "gdn2" and lay[i]["gdn2"]["allow_neg_eigval"] is True for i in range(8) if i not in attn_idx)
    # Passes ext_switches validation cleanly
    checked = components.ext_switches({"layout": lay, "feed_forward": "swiglu"})
    assert len(checked["layout"]) == 8

    # pin_last forces last layer into attention set
    lay_pin = kl_layout.select_kl_layout(scores, num_layers=8, num_attn=3, linear_mixer="kda", pin_last=True)
    attn_pin = [i for i, e in enumerate(lay_pin) if e["mixer"] == "attn"]
    assert attn_pin == [1, 3, 7]
    lay_pin2 = kl_layout.select_kl_layout(scores, num_layers=8, num_attn=2, linear_mixer="kda", pin_last=True)
    assert [i for i, e in enumerate(lay_pin2) if e["mixer"] == "attn"] == [3, 7]


def test_layer_cache_repeat_interleave_new_fields() -> None:
    torch = pytest.importorskip("torch")
    from nothingup.kernel.models.gpt_torch import LayerCache

    lc = LayerCache(
        k=torch.arange(6).view(2, 1, 1, 3).float(),
        path_w=torch.arange(4).view(2, 2).float(),
        path_beta=torch.tensor([1.0, 2.0]),
        attn_g=torch.tensor([[0.1], [0.2]]),
        log_linear_state={
            "S": [torch.ones(2, 2, 3), torch.full((2, 2, 3), 2.0)],
            "level_count": 3,
            "nested": {"k": torch.arange(4).view(2, 2).float()},
        },
    )
    rep = lc.repeat_interleave(3)
    assert rep.path_w is not None and rep.path_w.shape == (6, 2)
    assert torch.equal(rep.path_w[0], rep.path_w[2])
    assert rep.path_beta is not None and rep.path_beta.tolist() == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    assert rep.attn_g is not None and rep.attn_g.shape == (6, 1)
    assert rep.log_linear_state is not None
    assert rep.log_linear_state["level_count"] == 3
    assert rep.log_linear_state["S"][0].shape == (6, 2, 3)
    assert rep.log_linear_state["S"][1].shape == (6, 2, 3)
    assert rep.log_linear_state["nested"]["k"].shape == (6, 2)


def test_score_layer_kl_sensitivity_and_hook_cleanup() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class TinyMixer(nn.Module):
        def __init__(self, width: int, scale: float):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.eye(width) * scale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    class TinyBlock(nn.Module):
        def __init__(self, width: int, scale: float):
            super().__init__()
            self.attn = TinyMixer(width, scale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.attn(x)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(16, 8)
            self.layers = nn.ModuleList([TinyBlock(8, 0.05), TinyBlock(8, 2.0), TinyBlock(8, 0.1)])
            self.head = nn.Linear(8, 16, bias=False)

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            x = self.tok(tokens)
            for layer in self.layers:
                x = layer(x)
            return self.head(x)

    torch.manual_seed(0)
    model = TinyModel()
    batches = [torch.randint(0, 16, (2, 6)), torch.randint(0, 16, (2, 6))]
    scores = kl_layout.score_layer_kl_sensitivity(model, batches, ablation="zero")
    assert set(scores.keys()) == {0, 1, 2}
    assert all(v >= 0.0 for v in scores.values())
    # Layer 1 has much larger mixer scale so ablating it causes the largest KL shift
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]
    # Hooks must be completely removed
    for layer in model.layers:
        assert not layer.attn._forward_hooks

    # local_mean ablation also runs cleanly and cleans hooks
    scores_lm = kl_layout.score_layer_kl_sensitivity(model, batches, ablation="local_mean", local_window=3)
    assert set(scores_lm.keys()) == {0, 1, 2}
    for layer in model.layers:
        assert not layer.attn._forward_hooks

    layout = kl_layout.select_kl_layout(scores, num_layers=3, num_attn=1, linear_mixer="deltanet")
    assert [i for i, e in enumerate(layout) if e["mixer"] == "attn"] == [1]
