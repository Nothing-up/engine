"""Tests for Ostrom Audit #2 Fix #6: Q8_0 desktop export, HF trust_remote_code export,
WebGPU optimizer 'ostrom' dispatch, and native Apple Silicon MLX GPTExt port."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import torch
from mlx.utils import tree_flatten, tree_unflatten
from safetensors import safe_open

from nothingup.kernel import export
from nothingup.kernel.models import registry

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OPT_PATH = _REPO_ROOT / "scripts" / "op70" / "optimize_webgpu_q4.py"
_OPT_SPEC = importlib.util.spec_from_file_location("optimize_webgpu_q4_test", _OPT_PATH)
assert _OPT_SPEC is not None and _OPT_SPEC.loader is not None
_opt_mod = importlib.util.module_from_spec(_OPT_SPEC)
sys.modules["optimize_webgpu_q4_test"] = _opt_mod
_OPT_SPEC.loader.exec_module(_opt_mod)


def _ostrom_synthesis_spec(
    *,
    vocab: int = 256,
    width: int = 64,
    heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 16,
    context: int = 64,
    mhc_streams: int = 4,
    attn_res_block: int = 2,
    per_stream: bool = False,
    express_lane: int | None = None,
    attn_forget_bias: bool = False,
    with_mhc: bool = True,
    with_attn_res: bool = True,
    mtp: int = 0,
) -> dict[str, Any]:
    attn_res_cfg: dict[str, Any] | None = None
    if with_attn_res:
        attn_res_cfg = {"block": attn_res_block}
        if per_stream:
            attn_res_cfg["per_stream"] = True
        if express_lane is not None:
            attn_res_cfg["express_lane"] = express_lane
    model: dict[str, Any] = {
        "family": "gpt",
        "preset": "100m",
        "vocab": vocab,
        "context": context,
        "layers": 4,
        "width": width,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "norm": "rmsnorm",
        "positions": "nope",
        "qk_norm": True,
        "value_residual": True,
        "attn_gate": "softplus",
        "feed_forward": "swiglu",
        "deltanet": {"heads": heads, "head_dim": head_dim, "d_conv": 4, "allow_neg_eigval": False},
        "layout": [
            {"mixer": "kda", "feed_forward": "swiglu"},
            {"mixer": "gdn2", "feed_forward": "swiglu"},
            {"mixer": "kda", "feed_forward": "swiglu"},
            {
                "mixer": "attention",
                "positions": "nope",
                "attn_forget_gate": True,
                "attn_forget_bias": attn_forget_bias,
                "feed_forward": "swiglu",
            },
        ],
    }
    if with_mhc:
        model["mhc"] = {"streams": mhc_streams, "sinkhorn_iters": 20, "dynamic": True}
    if attn_res_cfg is not None:
        model["attn_res"] = attn_res_cfg
    if mtp > 0:
        model["mtp"] = mtp
    return {"name": "ostrom-synthesis-mini", "model": model}


def _build_torch_model(spec: dict[str, Any], seed: int = 1234) -> torch.nn.Module:
    torch.manual_seed(seed)
    m = spec["model"]
    model = registry.build(
        m["family"],
        m["preset"],
        int(m["vocab"]),
        int(m["context"]),
        m["positions"],
        backend="torch",
        kv_heads=int(m["kv_heads"]),
        layers=int(m["layers"]),
        width=int(m["width"]),
        heads=int(m["heads"]),
        **registry.hull_switches(m),
    )
    model.eval()
    return model


def _build_mlx_model(spec: dict[str, Any]):
    m = spec["model"]
    return registry.build(
        m["family"],
        m["preset"],
        int(m["vocab"]),
        int(m["context"]),
        m["positions"],
        backend="mlx",
        kv_heads=int(m["kv_heads"]),
        layers=int(m["layers"]),
        width=int(m["width"]),
        heads=int(m["heads"]),
        **registry.hull_switches(m),
    )


def _state_dict_to_numpy(model: torch.nn.Module) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().to(torch.float32).numpy().copy() for k, v in model.state_dict().items()}


def _load_exported_ostrom_module(out_dir: Path, suffix: str):
    """Dynamically load standalone `configuration_ostrom.py` + `modeling_ostrom.py` from `out_dir`."""
    pkg_name = f"_ostrom_export_{suffix}"
    cfg_spec = importlib.util.spec_from_file_location(f"{pkg_name}_cfg", out_dir / "configuration_ostrom.py")
    assert cfg_spec is not None and cfg_spec.loader is not None
    cfg_mod = importlib.util.module_from_spec(cfg_spec)
    sys.modules[f"{pkg_name}_cfg"] = cfg_mod
    # Provide alias so `from configuration_ostrom import OstromConfig` resolves to this exact export
    prev_cfg = sys.modules.get("configuration_ostrom")
    sys.modules["configuration_ostrom"] = cfg_mod
    try:
        cfg_spec.loader.exec_module(cfg_mod)
        mdl_spec = importlib.util.spec_from_file_location(f"{pkg_name}_mdl", out_dir / "modeling_ostrom.py")
        assert mdl_spec is not None and mdl_spec.loader is not None
        mdl_mod = importlib.util.module_from_spec(mdl_spec)
        sys.modules[f"{pkg_name}_mdl"] = mdl_mod
        mdl_spec.loader.exec_module(mdl_mod)
    finally:
        if prev_cfg is not None:
            sys.modules["configuration_ostrom"] = prev_cfg
        else:
            sys.modules.pop("configuration_ostrom", None)
    return cfg_mod, mdl_mod


# ------------------------------------------------------------------ 1. Q8_0 packing & export_ostrom_q8


@pytest.mark.parametrize("scale_dtype", ("f16", "f32"))
def test_q8_0_round_trip_accuracy(scale_dtype: str) -> None:
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((128, 256), dtype=np.float32)
    arr[0, :32] = 0.0  # ensure all-zero group doesn't produce NaN/inf
    packed, scales = export.pack_q8_0(arr, group_size=32, scale_dtype=scale_dtype)
    assert packed.dtype == np.int8
    assert packed.shape == arr.shape
    assert int(packed.min()) >= -127 and int(packed.max()) <= 127
    assert scales.dtype == (np.float16 if scale_dtype == "f16" else np.float32)
    assert scales.shape == (128, 8)
    deq = export.unpack_q8_0(packed, scales, group_size=32)
    max_err = float(np.max(np.abs(arr - deq)))
    assert np.isfinite(deq).all()
    assert max_err < 0.02, f"Q8_0 ({scale_dtype}) max_abs_err={max_err:.5f} >= 0.02"
    assert float(np.max(np.abs(deq[0, :32]))) == 0.0


def test_export_ostrom_q8_manifest_and_routing(tmp_path: Path) -> None:
    spec = _ostrom_synthesis_spec(mtp=1)
    model = _build_torch_model(spec)
    weights = _state_dict_to_numpy(model)
    assert any(k.startswith("mtp_heads.") for k in weights)

    out_dir = tmp_path / "ostrom-q8"
    export.export_ostrom_q8(spec, weights, out_dir, group_size=32, scale_dtype="f16")
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    blob = (out_dir / "weights.bin").read_bytes()

    assert manifest["format"] == "nothingup-ostrom-q8-v1"
    assert manifest["group_size"] == 32
    assert manifest["scales_dtype"] == "f16"
    assert manifest["total_bytes"] == len(blob)
    assert manifest["model"]["layer_types"] == ["kda", "gdn2", "kda", "nope_fox"]
    assert manifest["model"]["fox_layers"] == [3]
    assert manifest["model"]["mhc"] == {"streams": 4, "sinkhorn_iters": 20}
    assert manifest["model"]["attn_res"] == {"block": 2}

    tensors = manifest["tensors"]
    assert not any(k.startswith(("mtp.", "mtp_heads.")) for k in tensors)
    # f32 dynamics
    assert tensors["layers.0.delta.A_log"]["dtype"] == "f32"
    assert tensors["layers.1.gdn2.dt_bias"]["dtype"] == "f32"
    assert tensors["layers.3.attn.vmix"]["dtype"] == "f32"
    # f16 protected tensors
    assert tensors["layers.0.mhc1.b_res"]["dtype"] == "f16"
    assert tensors["layers.0.res1"]["dtype"] == "f16"
    assert tensors["res_f"]["dtype"] == "f16"
    assert tensors["layers.3.attn.forget_proj.weight"]["dtype"] == "f16"
    assert tensors["ln_f.weight"]["dtype"] == "f16"
    # q8_0 linear projections including tok.weight
    assert tensors["tok.weight"]["dtype"] == "q8_0"
    assert tensors["layers.0.delta.qkv.weight"]["dtype"] == "q8_0"
    assert tensors["layers.1.gdn2.w_proj.weight"]["dtype"] == "q8_0"
    assert tensors["layers.2.mlp.up.weight"]["dtype"] == "q8_0"
    # SwiGLU hidden=171 (from width=64) is not divisible by group_size=32, so down.weight falls back to f16
    assert tensors["layers.2.mlp.down.weight"]["dtype"] == "f16"

    # Verify 16-byte alignment and exact binary round-trip for a q8_0 tensor
    t_info = tensors["layers.1.gdn2.w_proj.weight"]
    assert t_info["offset"] % 16 == 0
    assert t_info["scales_offset"] % 16 == 0
    packed = np.frombuffer(blob[t_info["offset"] : t_info["offset"] + t_info["bytes"]], dtype=np.int8).reshape(
        t_info["shape"]
    )
    scales = np.frombuffer(
        blob[t_info["scales_offset"] : t_info["scales_offset"] + t_info["scales_bytes"]], dtype="<f2"
    ).reshape(t_info["shape"][0], t_info["shape"][1] // 32)
    deq = export.unpack_q8_0(packed, scales, group_size=32)
    assert float(np.max(np.abs(deq - weights["layers.1.gdn2.w_proj.weight"]))) < 0.01

    # keep_embeddings_fp16=True routes tok.weight to f16
    out_fp16_emb = tmp_path / "ostrom-q8-fp16emb"
    export.export_ostrom_q8(spec, weights, out_fp16_emb, group_size=32, scale_dtype="f16", keep_embeddings_fp16=True)
    m2 = json.loads((out_fp16_emb / "manifest.json").read_text(encoding="utf-8"))
    assert m2["tensors"]["tok.weight"]["dtype"] == "f16"

    # Unsupported MoE spec must be refused
    bad_spec = _ostrom_synthesis_spec()
    bad_spec["model"]["feed_forward"] = "moe"
    with pytest.raises(ValueError, match="does not support"):
        export.export_ostrom_q8(bad_spec, weights, tmp_path / "bad")


# ------------------------------------------------------------------ 2. export_hf_ostrom parity


@pytest.mark.parametrize(
    "kwargs",
    [
        {"per_stream": False, "express_lane": None, "attn_forget_bias": False, "mtp": 1},
        {"per_stream": True, "express_lane": 0, "attn_forget_bias": True, "mtp": 0},
    ],
)
def test_export_hf_ostrom_standalone_parity(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    spec = _ostrom_synthesis_spec(**kwargs)
    pt_model = _build_torch_model(spec, seed=42)
    weights = _state_dict_to_numpy(pt_model)

    out_dir = tmp_path / f"hf-ostrom-ps{int(kwargs['per_stream'])}"
    export.export_hf_ostrom(spec, weights, out_dir, dtype="float32")

    for fname in (
        "model.safetensors",
        "config.json",
        "configuration_ostrom.py",
        "modeling_ostrom.py",
        "generation_config.json",
        "chat_template.jinja",
        "README.md",
    ):
        assert (out_dir / fname).is_file(), f"Missing exported file {fname}"

    cfg_json = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["model_type"] == "ostrom"
    assert cfg_json["auto_map"] == {
        "AutoConfig": "configuration_ostrom.OstromConfig",
        "AutoModelForCausalLM": "modeling_ostrom.OstromForCausalLM",
    }
    assert cfg_json["layer_types"] == ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    assert cfg_json["ostrom_layer_types"] == ["kda", "gdn2", "kda", "nope_fox"]
    assert cfg_json["mhc"]["streams"] == 4
    assert cfg_json["attn_res"]["block"] == 2
    assert cfg_json["attn_res"]["per_stream"] == kwargs["per_stream"]
    assert cfg_json["attn_forget_gate"] is True
    assert cfg_json["attn_forget_bias"] == kwargs["attn_forget_bias"]

    cfg_mod, mdl_mod = _load_exported_ostrom_module(out_dir, f"ps{int(kwargs['per_stream'])}")
    hf_cfg = cfg_mod.OstromConfig.from_pretrained(str(out_dir))
    hf_model = mdl_mod.OstromForCausalLM(hf_cfg)
    sd: dict[str, torch.Tensor] = {}
    with safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            assert not k.startswith(("mtp.", "mtp_heads."))
            sd[k] = f.get_tensor(k)
    missing, unexpected = hf_model.load_state_dict(sd, strict=False)
    assert not unexpected, f"Unexpected keys in HF Ostrom model: {unexpected}"
    assert not missing, f"Missing keys in HF Ostrom model: {missing}"
    hf_model.eval()

    torch.manual_seed(99)
    tokens = torch.randint(0, spec["model"]["vocab"], (2, 24), dtype=torch.long)
    with torch.no_grad():
        pt_logits = pt_model(tokens)
        hf_out = hf_model(tokens, use_cache=False)
        hf_logits = hf_out.logits
        diff = float((pt_logits - hf_logits).abs().max().item())
    assert diff < 1e-3, f"HF Ostrom vs PyTorch GPTExt max_abs_diff={diff:.6e} >= 1e-3"

    # Verify incremental KV + FoX + KDA + GDN-2 cache decoding matches full prefill
    with torch.no_grad():
        pre = hf_model(tokens[:, :16], use_cache=True)
        past = pre.past_key_values
        dec_logits = [pre.logits]
        for t in range(16, 24):
            step = hf_model(tokens[:, t : t + 1], past_key_values=past, use_cache=True)
            past = step.past_key_values
            dec_logits.append(step.logits)
        full_dec = torch.cat(dec_logits, dim=1)
        cache_diff = float((hf_logits - full_dec).abs().max().item())
    assert cache_diff < 1e-3, f"HF Ostrom cache decode max_abs_diff={cache_diff:.6e} >= 1e-3"


def test_export_hf_ostrom_bfloat16_dynamics_f32_and_bpe_tok(tmp_path: Path) -> None:
    spec = _ostrom_synthesis_spec(mtp=1)
    pt_model = _build_torch_model(spec, seed=11)
    weights = _state_dict_to_numpy(pt_model)

    class _FakeTK:
        def save(self, path: str) -> None:
            Path(path).write_text(
                json.dumps(
                    {
                        "version": "1.0",
                        "added_tokens": [
                            {"id": 0, "content": "<pad>", "special": True},
                            {"id": 1, "content": "<bos>", "special": True},
                            {"id": 2, "content": "<end>", "special": True},
                        ],
                    }
                ),
                encoding="utf-8",
            )

    class _FakeDolma2Tok:
        tk = _FakeTK()
        bos_id = 1
        eos_id = 2

    out_dir = tmp_path / "hf-ostrom-bf16"
    export.export_hf_ostrom(spec, weights, out_dir, tok=_FakeDolma2Tok(), dtype="bfloat16")
    assert (out_dir / "tokenizer.json").is_file()
    assert (out_dir / "tokenizer_config.json").is_file()
    assert (out_dir / "special_tokens_map.json").is_file()
    with safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        assert f.get_tensor("layers.0.delta.A_log").dtype == torch.float32
        assert f.get_tensor("layers.1.gdn2.dt_bias").dtype == torch.float32
        assert f.get_tensor("layers.3.attn.vmix").dtype == torch.float32
        assert f.get_tensor("tok.weight").dtype == torch.bfloat16
        assert not any(k.startswith(("mtp.", "mtp_heads.")) for k in f.keys())


# ------------------------------------------------------------------ 3. optimize_webgpu_q4.py 'ostrom' dispatch


def test_optimize_webgpu_q4_ostrom_profile_and_auto(tmp_path: Path) -> None:
    spec = _ostrom_synthesis_spec()
    model = _build_torch_model(spec)
    weights = _state_dict_to_numpy(model)

    assert _opt_mod.resolve_effective_profile(spec, "ostrom") == "ostrom"
    assert _opt_mod.resolve_effective_profile(spec, "auto") == "ostrom"
    assert _opt_mod.resolve_effective_profile(spec, "hargrave") == "hargrave"
    # Backwards compatibility for existing Wave 4 test contract
    assert _opt_mod.resolve_effective_profile(spec, "ned-kelly") == "hargrave"

    plain_spec = {"name": "plain", "model": {"family": "gpt", "preset": "100m", "mixer": "attention"}}
    assert _opt_mod.resolve_effective_profile(plain_spec, "auto") == "ned-kelly"

    est = _opt_mod.estimate_bundle_bytes(weights, 32, {}, scale_dtype="f16", profile="ostrom")
    out_dir = tmp_path / "webgpu-ostrom"
    export.export_webgpu_ostrom_q4(spec, weights, out_dir, group_size=32, scale_dtype="f16")
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "nothingup-ostrom-q4-v1"
    assert est == int(manifest["total_bytes"])


# ------------------------------------------------------------------ 4. Native Apple Silicon MLX GPTExt parity


@pytest.mark.parametrize(
    "case",
    [
        {"with_mhc": True, "with_attn_res": True, "per_stream": False, "express_lane": None, "attn_forget_bias": False},
        {"with_mhc": True, "with_attn_res": True, "per_stream": True, "express_lane": 0, "attn_forget_bias": True},
        {"with_mhc": True, "with_attn_res": False, "per_stream": False, "express_lane": None, "attn_forget_bias": False},
        {"with_mhc": False, "with_attn_res": True, "per_stream": False, "express_lane": None, "attn_forget_bias": False},
    ],
)
def test_mlx_gpt_ext_ostrom_synthesis_parity(case: dict[str, Any]) -> None:
    spec = _ostrom_synthesis_spec(**case)
    pt_model = _build_torch_model(spec, seed=2027)
    mx_model = _build_mlx_model(spec)

    pt_sd = _state_dict_to_numpy(pt_model)
    mx_flat = dict(tree_flatten(mx_model.parameters()))

    assert set(pt_sd.keys()) == set(mx_flat.keys()), (
        f"Parameter key mismatch:\n"
        f"  only_pt={sorted(set(pt_sd) - set(mx_flat))}\n"
        f"  only_mx={sorted(set(mx_flat) - set(pt_sd))}"
    )

    loaded: list[tuple[str, mx.array]] = []
    for k, arr in pt_sd.items():
        assert tuple(arr.shape) == tuple(mx_flat[k].shape), f"Shape mismatch on {k}: pt={arr.shape} vs mx={mx_flat[k].shape}"
        loaded.append((k, mx.array(arr, dtype=mx.float32)))
    mx_model.update(tree_unflatten(loaded))
    mx.eval(mx_model.parameters())

    torch.manual_seed(314)
    tokens_pt = torch.randint(0, spec["model"]["vocab"], (2, 24), dtype=torch.long)
    tokens_mx = mx.array(tokens_pt.numpy(), dtype=mx.int32)

    with torch.no_grad():
        pt_logits = pt_model(tokens_pt).float().numpy()
    # Exact IEEE-754 FP32 mathematical parity (Apple Silicon Metal GPU matmul in mlx 0.32.5 uses TF32 rounding)
    with mx.stream(mx.cpu):
        mx_logits_cpu = np.array(mx_model(tokens_mx).astype(mx.float32))
    cpu_diff = float(np.max(np.abs(pt_logits - mx_logits_cpu)))
    assert np.isfinite(mx_logits_cpu).all()
    assert cpu_diff < 1e-3, f"MLX (FP32) vs PyTorch GPTExt max_abs_diff={cpu_diff:.6e} >= 1e-3 (case={case})"

    # Also check default device (Metal GPU) executes cleanly with tight tolerance
    mx_logits_gpu = np.array(mx_model(tokens_mx).astype(mx.float32))
    gpu_diff = float(np.max(np.abs(pt_logits - mx_logits_gpu)))
    assert np.isfinite(mx_logits_gpu).all()
    assert gpu_diff < 5e-3, f"MLX (default GPU) vs PyTorch GPTExt max_abs_diff={gpu_diff:.6e} >= 5e-3 (case={case})"
