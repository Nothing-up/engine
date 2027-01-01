"""Tests for Ostrom Waves B & C hardening (Track 2).

Covers:
  1. `runtime_guard.py`: 5-shelf AttnRes guard `(3, 7, 11, 15, 19)`, L18 note, and backward-compatible
     `load_persona_probes` loading for legacy JSONs specifying `[15]`.
  2. `make_hargrave_phaseb_bicameral.py`:
     - `recommended_stage1_lr_mult` gentle `wsd-slope` glide (`1a` constant, `1b` `1.10 -> 1.00 -> 0.88 -> 0.75`).
     - `build_continue_leg_spec` `fp8` normalization and `enable_ema`.
     - `stage2_spec` de-shock (`use_ema=True`, `inherit_optimizer=False`, `warmup_steps=150`, `ema` on,
       `1.0B` `8K` constant-LR warmup phase + monotonically increasing `until_tokens`), validated with
       `RunSpec.from_dict` and `refuse_unsupported` (both with and without deadzone ramp).
     - `stage3a_spec` Fault #7 fix (`data.mix == {stage3a_megashard_uri: 1.0}`).
     - `export_profiles["persona_probes"]` Fault #6 fix (`[10, 14, 17]`, `[3, 7, 11, 15, 19]`, `l18_note`).
     - `build_flagship_plan` returns `ok=True` and `charter_version == "3.5.1"`.
  3. `launch_hargrave_flagship_leg.py`:
     - CLI dry-run with `--fp8 false --enable-ema --mtp-weight 0.05 --context 2048`.
     - `build_leg_delta` emits `optim.fp8`, `optim.ema`, `optim.mtp_weight` (valid `charter_catalogue.py` keys).
     - `validate_leg_spec` surfaces `fp8`, `enable_ema`, `mtp_weight`, `context`.
  4. `build_hargrave_stage3_datasets.py`:
     - Fault #8 fix: `"tool_summary"` moved from `tool_restraint_when2call` into
       `voltaire_swift_anti_slop_cosplay`.
     - `anti_sycophancy_epistemic_backbone` rebalanced to `75%` direct / `25%` `identity_and_humility`.
     - Stage 3B manifest emits `pre_stage3b_fisher_scrub_recommended: True`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nothingup.kernel.spec import RunSpec
from nothingup.kernel.step_torch import refuse_unsupported
from nothingup.watchdog.runtime_guard import (
    OSTROM_SYNTHESIS_ATTNRES_SHELVES,
    OSTROM_SYNTHESIS_L18_NOTE,
    CrossLayerSecondaryProbe,
    HybridPersonaProbeConfig,
    NativeSwiGLUTopKProbe,
    TwoLayerMLPProbe,
    export_persona_probes,
    load_persona_probes,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(stem: str) -> Any:
    path = _REPO_ROOT / "scripts" / f"{stem}.py"
    mod_name = f"_test_wave_bc_{stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_hybrid_cfg(
    *,
    layer_index: int = 10,
    swiglu_layer: int = 14,
    cross_layer: int = 17,
    avoid: tuple[int, ...] | None = None,
) -> HybridPersonaProbeConfig:
    rng = np.random.default_rng(7)
    d = 16
    sv = rng.normal(size=(d,)).astype(np.float32)
    ov = rng.normal(size=(d,)).astype(np.float32)
    mlp = TwoLayerMLPProbe(
        W1=rng.normal(size=(4, d)).astype(np.float32),
        b1=np.zeros((4,), dtype=np.float32),
        W2=np.ones((4,), dtype=np.float32),
        b2=0.0,
    )
    sw = NativeSwiGLUTopKProbe(
        layer_index=swiglu_layer,
        neuron_indices=(0, 1, 2, 3),
        weights=np.full((4,), 0.25, dtype=np.float32),
    )
    cl = CrossLayerSecondaryProbe(
        layer_index=cross_layer,
        sycophancy_vector=rng.normal(size=(d,)).astype(np.float32),
        oversight_honesty_vector=rng.normal(size=(d,)).astype(np.float32),
        sycophancy_max_threshold=0.5,
        oversight_honesty_min_threshold=-0.5,
    )
    kwargs: dict[str, Any] = {}
    if avoid is not None:
        kwargs["avoid_attnres_shelf_layers"] = avoid
    return HybridPersonaProbeConfig(
        model_id="ostrom-synthesis-384m",
        layer_index=layer_index,
        sycophancy_vector=sv,
        oversight_honesty_vector=ov,
        sycophancy_max_threshold=0.5,
        oversight_honesty_min_threshold=-0.5,
        two_layer_mlp=mlp,
        native_swiglu_topk=sw,
        cross_layer_secondary=cl,
        **kwargs,
    )


def test_runtime_guard_five_attnres_shelves_and_backcompat_loading(tmp_path: Path) -> None:
    assert OSTROM_SYNTHESIS_ATTNRES_SHELVES == (3, 7, 11, 15, 19)
    assert "native_swiglu_topk" in OSTROM_SYNTHESIS_L18_NOTE
    assert "0.177" in OSTROM_SYNTHESIS_L18_NOTE

    cfg = _make_hybrid_cfg()
    assert cfg.avoid_attnres_shelf_layers == (3, 7, 11, 15, 19)

    # Every AttnRes shelf fails closed by default
    for shelf in (3, 7, 11, 15, 19):
        with pytest.raises(ValueError, match="avoided AttnRes shelf"):
            _make_hybrid_cfg(layer_index=shelf)
        with pytest.raises(ValueError, match="avoided AttnRes shelf"):
            _make_hybrid_cfg(swiglu_layer=shelf)
        with pytest.raises(ValueError, match="avoided AttnRes shelf"):
            _make_hybrid_cfg(cross_layer=shelf)

    # Legacy serialized JSON explicitly specifying [15] stays loadable (e.g. cross_layer=19)
    legacy_cfg = _make_hybrid_cfg(layer_index=10, swiglu_layer=14, cross_layer=19, avoid=(15,))
    legacy_path = tmp_path / "legacy_v2_probes.json"
    export_persona_probes(legacy_path, legacy_cfg)
    loaded_legacy = load_persona_probes(legacy_path)
    assert isinstance(loaded_legacy, HybridPersonaProbeConfig)
    assert loaded_legacy.avoid_attnres_shelf_layers == (15,)
    assert loaded_legacy.cross_layer_secondary.layer_index == 19

    # Serialized JSON missing `avoid_attnres_shelf_layers` defaults to all 5 shelves
    raw = json.loads(legacy_path.read_text(encoding="utf-8"))
    del raw["avoid_attnres_shelf_layers"]
    raw["cross_layer_secondary"]["layer_index"] = 17
    missing_path = tmp_path / "missing_shelves_v2.json"
    missing_path.write_text(json.dumps(raw), encoding="utf-8")
    loaded_default = load_persona_probes(missing_path)
    assert isinstance(loaded_default, HybridPersonaProbeConfig)
    assert loaded_default.avoid_attnres_shelf_layers == (3, 7, 11, 15, 19)


def test_recommended_stage1_lr_mult_and_continue_leg_fp8_ema() -> None:
    pb = _load_script("make_hargrave_phaseb_bicameral")

    assert pb.recommended_stage1_lr_mult("1a", 5.0, base_lr_mult=1.2) == 1.2
    assert pb.recommended_stage1_lr_mult("1a", 20.0, base_lr_mult=1.4) == 1.4
    assert pb.recommended_stage1_lr_mult("1b", 20.0, base_lr_mult=1.2) == 1.1
    assert pb.recommended_stage1_lr_mult("1b", 35.0, base_lr_mult=1.2) == 1.0
    assert pb.recommended_stage1_lr_mult("1b", 50.0, base_lr_mult=1.2) == 0.88
    assert pb.recommended_stage1_lr_mult("1b", 65.0, base_lr_mult=1.2) == 0.75
    assert pb.recommended_stage1_lr_mult("1b", 65.0, base_lr_mult=1.4) == round(0.75 * (1.4 / 1.2), 4)

    for raw in ("false", "bf16", "off", False):
        sp = pb.build_continue_leg_spec(
            finalist="phaseb-synthesis",
            leg=2,
            regime="1a",
            parent_run="333m@hargrave-phaseb-synthesis-s42",
            parent_step=4864,
            fp8=raw,
            enable_ema=True,
            cards=1,
        )
        RunSpec.from_dict(sp).check_backend("torch")
        refuse_unsupported(sp)
        assert sp["optim"]["fp8"] is False
        assert "ema" in sp["optim"]
        assert sp["execution"]["ema_device"] == "cpu"

    sp_auto = pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=2,
        regime="1a",
        parent_run="333m@hargrave-phaseb-synthesis-s42",
        parent_step=4864,
        fp8="auto",
        enable_ema=False,
        cards=1,
    )
    assert sp_auto["optim"]["fp8"] == "auto"
    assert "ema" not in sp_auto["optim"]


def test_flagship_stage2_deshock_stage3a_replay_and_persona_probe_profile() -> None:
    pb = _load_script("make_hargrave_phaseb_bicameral")

    bundle = pb.build_flagship_cooldown_specs(
        winner="phaseb-synthesis",
        stage2_deadzone_ramp=(0.01, 0.02),
    )
    s2 = bundle["runs"]["stage2-synthesis-8k-kd"]
    RunSpec.from_dict(s2).check_backend("torch")
    refuse_unsupported(s2)

    assert s2["seeded_from"]["use_ema"] is True
    assert s2["seeded_from"]["inherit_optimizer"] is False
    assert s2["optim"]["warmup_steps"] == 150
    assert "ema" in s2["optim"]
    assert s2["execution"]["ema_device"] == "cpu"

    # Initial 1.0B 8K warmup phase + monotonic deadzone phases up to 12.0B
    phases = s2["phases"]
    assert phases[0]["name"] == "stage2-8k-ctx-warmup"
    assert phases[0]["until_tokens"] == 1_000_000_000
    assert phases[0]["context"] == 8192
    assert phases[0]["schedule"] == "constant"
    assert phases[0]["lr_scale"] == 1.0
    assert phases[0]["mtp_weight"] == 0.0
    assert phases[0]["fp8"] is False
    assert phases[0]["save_checkpoint"] is True
    utoks = [p["until_tokens"] for p in phases]
    assert utoks == sorted(utoks) and len(set(utoks)) == len(utoks)
    assert utoks[-1] == 12_000_000_000
    assert phases[1]["lr_scale"][0] == 1.0
    assert phases[-1]["lr_scale"][1] == 0.05

    # inherit_optimizer=True sets warmup_steps=0
    bundle_inh = pb.build_flagship_cooldown_specs(
        winner="phaseb-synthesis",
        stage2_inherit_optimizer=True,
        stage2_8k_warmup_tokens=0,
    )
    s2_inh = bundle_inh["runs"]["stage2-synthesis-8k-kd"]
    assert s2_inh["optim"]["warmup_steps"] == 0
    assert s2_inh["seeded_from"]["inherit_optimizer"] is True
    assert len(s2_inh["phases"]) == 1

    # Fault #7: Stage 3A single-count replay mix
    s3a = bundle["runs"]["stage3a-synthesis-kd-whisper"]
    RunSpec.from_dict(s3a).check_backend("torch")
    refuse_unsupported(s3a)
    assert s3a["data"]["mix"] == {
        "az://thorp-shards/megashards/hargrave-flagship-s3a-kd-whisper-v1": 1.0
    }

    # Fault #6: Export persona probe profile avoids all 5 AttnRes shelves and warns on L18
    pp = bundle["export_profiles"]["persona_probes"]
    assert pp["preferred_layers"] == [10, 14, 17]
    assert pp["avoid_attnres_shelf_layers"] == [3, 7, 11, 15, 19]
    assert "native_swiglu_topk" in pp["l18_note"]
    assert "BatchTopK" in pp["l18_note"]

    plan = pb.build_flagship_plan()
    assert plan["ok"] is True
    assert plan["charter_version"] == "3.5.2"


def test_launcher_cli_fp8_ema_mtp_context_and_delta(capsys: pytest.CaptureFixture[str]) -> None:
    launcher = _load_script("launch_hargrave_flagship_leg")
    parent_id = "3906f952f606b837a188e8699102bc8172f52721"

    rc = launcher.main(
        [
            "--parent-run-id",
            parent_id,
            "--leg",
            "2",
            "--cards",
            "1",
            "--fp8",
            "false",
            "--enable-ema",
            "--mtp-weight",
            "0.05",
            "--context",
            "2048",
            "--dry-run",
            "--skip-gate",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["fp8"] is False
    assert out["enable_ema"] is True
    assert out["mtp_weight"] == 0.05
    assert out["context"] == 2048
    assert "optim.fp8" in out["delta_keys"]
    assert "optim.ema" in out["delta_keys"]
    assert "optim.mtp_weight" in out["delta_keys"]
    assert "optim.enable_ema" not in out["delta_keys"]


def test_stage3b_bucket_purification_anti_sycophancy_75_25_and_manifest() -> None:
    s3 = _load_script("build_hargrave_stage3_datasets")

    assert "tool_summary" not in s3._BUCKET_CATEGORIES["tool_restraint_when2call"]
    assert s3._BUCKET_CATEGORIES["tool_restraint_when2call"] == (
        "tools_present_direct_answer",
        "impossible_tool_refusal",
    )
    assert "tool_summary" in s3._BUCKET_CATEGORIES["voltaire_swift_anti_slop_cosplay"]

    pairs = s3.build_stage3b_kl_dpo_pairs(limit=400, seed=42)
    ep_pairs = [p for p in pairs if p.get("bucket") == "anti_sycophancy_epistemic_backbone"]
    assert len(ep_pairs) > 0
    n_id = sum(1 for p in ep_pairs if ":identity_and_humility:" in str(p.get("id", "")))
    n_direct = sum(1 for p in ep_pairs if ":direct:" in str(p.get("id", "")))
    assert n_id + n_direct == len(ep_pairs)
    assert n_id == len(ep_pairs) // 4
    assert n_direct == len(ep_pairs) - n_id
    assert n_direct / len(ep_pairs) >= 0.74

    tr_pairs = [p for p in pairs if p.get("bucket") == "tool_restraint_when2call"]
    assert all(p.get("category") != "tool_summary" for p in tr_pairs)

    manifest = s3._summarize_3b(pairs)
    assert manifest["pre_stage3b_fisher_scrub_recommended"] is True
