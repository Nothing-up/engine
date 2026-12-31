"""Unified PyTorch inference, steering, hidden-state, attention, DLA & head-ablation adapter.

Wraps either:
  - Nothing Up `GPTExt` (`backend="torch"`, all 7 Ostrom hulls + Ned Kelly), OR
  - Any HuggingFace `AutoModelForCausalLM` (Llama, Qwen2/3, Gemma3, GPT2, GPTNeoX,
    Granite dense/hybrid, Falcon-H1 hybrid, LFM2.5 hybrid, Olmicro hybrid, Mamba pure SSM).

Provides a single frozen interface across pure Transformers, pure SSMs, and hybrid architectures
so mechanistic probes (`attractors`, `kombine`, `heads_v2`) execute identically across every model.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ORIG_CONV1D = F.conv1d
_FAST_CONV1D_INSTALLED = False
_TF5_SHIMS_INSTALLED = False


def _infer_input_embed_param_name(model: Any) -> str | None:
    """Discover the actual parameter name of the model's input embeddings instead of hardcoding `model.embed_tokens.weight`."""
    get_in = getattr(model, "get_input_embeddings", None)
    if not callable(get_in):
        return None
    try:
        emb = get_in()
    except Exception:  # noqa: BLE001
        return None
    if emb is None:
        return None
    for name, mod in model.named_modules():
        if mod is emb and name:
            return f"{name}.weight"
    return None


@contextlib.contextmanager
def transformers5_remote_code_shims():
    """Temporarily install transformers 5.x remote-code shims and restore originals on exit."""
    import transformers.integrations as _tf_integ
    import transformers.masking_utils as _tf_mask
    import transformers.modeling_rope_utils as _tf_rope
    import transformers.utils.import_utils as _tf_iu
    from transformers.modeling_utils import PreTrainedModel

    saved_attrs: list[tuple[Any, str, bool, Any]] = []

    def _set(obj: Any, attr: str, val: Any) -> None:
        had = hasattr(obj, attr)
        old = getattr(obj, attr, None)
        saved_attrs.append((obj, attr, had, old))
        setattr(obj, attr, val)

    saved_llama3 = _tf_rope.ROPE_INIT_FUNCTIONS.get("llama3")
    had_llama3 = "llama3" in _tf_rope.ROPE_INIT_FUNCTIONS
    try:
        if not hasattr(_tf_iu, "is_torch_fx_available"):
            _set(_tf_iu, "is_torch_fx_available", lambda: False)
        if not hasattr(_tf_integ, "use_kernel_func_from_hub") and hasattr(
            _tf_integ, "use_kernel_forward_from_hub"
        ):
            _set(_tf_integ, "use_kernel_func_from_hub", _tf_integ.use_kernel_forward_from_hub)
        for _dec_name in ("use_kernel_func_from_hub", "use_kernelized_func"):
            if not hasattr(_tf_integ, _dec_name):
                _set(_tf_integ, _dec_name, lambda *_a, **_kw: (lambda obj: obj))

        def _compute_default_rope(config: Any, device: Any = None, seq_len: Any = None, **_kw: Any):
            text_cfg = getattr(config, "text_config", None) or config
            rp = getattr(text_cfg, "rope_parameters", None) or {}
            base = float(
                getattr(text_cfg, "rope_theta", None)
                or (rp.get("rope_theta") if isinstance(rp, dict) else None)
                or 10000.0
            )
            head_dim = getattr(text_cfg, "head_dim", None) or (text_cfg.hidden_size // text_cfg.num_attention_heads)
            dim = int(head_dim * float(getattr(text_cfg, "partial_rotary_factor", 1.0)))
            inv_freq = 1.0 / (
                base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float32) / dim)
            )
            return inv_freq, 1.0

        if had_llama3 and saved_llama3 is not None:
            def _compat_llama3(config: Any, device: Any = None, **kw: Any):
                rp = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
                if isinstance(rp, dict) and rp.get("rope_type") == "default" and "factor" not in rp:
                    return _compute_default_rope(config, device, **kw)
                return saved_llama3(config, device, **kw)

            _tf_rope.ROPE_INIT_FUNCTIONS["llama3"] = _compat_llama3

        _orig_get_tied = PreTrainedModel.get_expanded_tied_weights_keys

        def _compat_get_tied(self: Any, all_submodels: bool = False):
            tk = getattr(self, "_tied_weights_keys", None)
            if isinstance(tk, list):
                target = _infer_input_embed_param_name(self) or "model.embed_tokens.weight"
                self._tied_weights_keys = {k: target for k in tk}
            return _orig_get_tied(self, all_submodels=all_submodels)

        _set(PreTrainedModel, "get_expanded_tied_weights_keys", _compat_get_tied)

        _orig_ccm = _tf_mask.create_causal_mask
        _ccm_params = set(inspect.signature(_orig_ccm).parameters)

        @functools.wraps(_orig_ccm)
        def _compat_ccm(*args: Any, **kwargs: Any):
            if "input_embeds" in kwargs and "inputs_embeds" not in kwargs and "inputs_embeds" in _ccm_params:
                kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
            if "cache_position" in kwargs and "cache_position" not in _ccm_params:
                cp = kwargs.pop("cache_position")
                if "position_ids" not in kwargs and "position_ids" in _ccm_params and cp is not None:
                    kwargs["position_ids"] = cp.unsqueeze(0) if cp.ndim == 1 else cp
            if "past_key_values" in kwargs and "cache" in _ccm_params and "cache" not in kwargs:
                kwargs["cache"] = kwargs.pop("past_key_values")
            if "cache" in _ccm_params and "cache" not in kwargs:
                kwargs["cache"] = None
            return _orig_ccm(*args, **kwargs)

        _set(_tf_mask, "create_causal_mask", _compat_ccm)
        yield
    finally:
        for obj, attr, had, old in reversed(saved_attrs):
            if had:
                setattr(obj, attr, old)
            elif hasattr(obj, attr):
                delattr(obj, attr)
        if had_llama3:
            _tf_rope.ROPE_INIT_FUNCTIONS["llama3"] = saved_llama3
        elif "llama3" in _tf_rope.ROPE_INIT_FUNCTIONS:
            del _tf_rope.ROPE_INIT_FUNCTIONS["llama3"]


def install_transformers5_remote_code_shims() -> bool:
    """Install idempotent compatibility shims for legacy `trust_remote_code` models on transformers 5.x."""
    global _TF5_SHIMS_INSTALLED
    if _TF5_SHIMS_INSTALLED:
        return False

    import transformers.integrations as _tf_integ
    import transformers.masking_utils as _tf_mask
    import transformers.modeling_rope_utils as _tf_rope
    import transformers.utils.import_utils as _tf_iu
    from transformers.modeling_utils import PreTrainedModel

    if not hasattr(_tf_iu, "is_torch_fx_available"):
        _tf_iu.is_torch_fx_available = lambda: False

    if not hasattr(_tf_integ, "use_kernel_func_from_hub") and hasattr(
        _tf_integ, "use_kernel_forward_from_hub"
    ):
        _tf_integ.use_kernel_func_from_hub = _tf_integ.use_kernel_forward_from_hub
    for _dec_name in ("use_kernel_func_from_hub", "use_kernelized_func"):
        if not hasattr(_tf_integ, _dec_name):
            setattr(_tf_integ, _dec_name, lambda *_a, **_kw: (lambda obj: obj))

    def _compute_default_rope(config: Any, device: Any = None, seq_len: Any = None, **_kw: Any):
        text_cfg = getattr(config, "text_config", None) or config
        rp = getattr(text_cfg, "rope_parameters", None) or {}
        base = float(
            getattr(text_cfg, "rope_theta", None)
            or (rp.get("rope_theta") if isinstance(rp, dict) else None)
            or 10000.0
        )
        head_dim = getattr(text_cfg, "head_dim", None) or (text_cfg.hidden_size // text_cfg.num_attention_heads)
        dim = int(head_dim * float(getattr(text_cfg, "partial_rotary_factor", 1.0)))
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float32) / dim)
        )
        return inv_freq, 1.0

    if "llama3" in _tf_rope.ROPE_INIT_FUNCTIONS:
        _orig_llama3 = _tf_rope.ROPE_INIT_FUNCTIONS["llama3"]

        def _compat_llama3(config: Any, device: Any = None, **kw: Any):
            rp = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
            if isinstance(rp, dict) and rp.get("rope_type") == "default" and "factor" not in rp:
                return _compute_default_rope(config, device, **kw)
            return _orig_llama3(config, device, **kw)

        _tf_rope.ROPE_INIT_FUNCTIONS["llama3"] = _compat_llama3

    _orig_get_tied = PreTrainedModel.get_expanded_tied_weights_keys

    def _compat_get_tied(self: Any, all_submodels: bool = False):
        tk = getattr(self, "_tied_weights_keys", None)
        if isinstance(tk, list):
            target = _infer_input_embed_param_name(self) or "model.embed_tokens.weight"
            self._tied_weights_keys = {k: target for k in tk}
        return _orig_get_tied(self, all_submodels=all_submodels)

    PreTrainedModel.get_expanded_tied_weights_keys = _compat_get_tied

    _orig_ccm = _tf_mask.create_causal_mask
    _ccm_params = set(inspect.signature(_orig_ccm).parameters)

    @functools.wraps(_orig_ccm)
    def _compat_ccm(*args: Any, **kwargs: Any):
        if "input_embeds" in kwargs and "inputs_embeds" not in kwargs and "inputs_embeds" in _ccm_params:
            kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
        if "cache_position" in kwargs and "cache_position" not in _ccm_params:
            cp = kwargs.pop("cache_position")
            if "position_ids" not in kwargs and "position_ids" in _ccm_params and cp is not None:
                kwargs["position_ids"] = cp.unsqueeze(0) if cp.ndim == 1 else cp
        if "past_key_values" in kwargs and "cache" in _ccm_params and "cache" not in kwargs:
            kwargs["cache"] = kwargs.pop("past_key_values")
        if "cache" in _ccm_params and "cache" not in kwargs:
            kwargs["cache"] = None
        return _orig_ccm(*args, **kwargs)

    _tf_mask.create_causal_mask = _compat_ccm
    _TF5_SHIMS_INSTALLED = True
    return True


def patch_legacy_remote_model(model: nn.Module, *, device: Any, dtype: torch.dtype) -> nn.Module:
    """Fix post-load non-persistent rotary buffers and `cache`->`past_key_values` forwarding on legacy remote models."""
    from transformers.cache_utils import DynamicCache

    # Unconditionally rebuild non-persistent rotary buffers (e.g., MiniCPMLongRoPE, MaincoderRotaryEmbedding)
    # because transformers 5.x meta-device init can materialize them as all-zeros or NaNs.
    for mod in model.modules():
        if hasattr(mod, "_set_cos_sin_cache") and hasattr(mod, "dim") and hasattr(mod, "base"):
            inv_freq = 1.0 / (
                mod.base ** (torch.arange(0, mod.dim, 2, dtype=torch.float32, device=device) / mod.dim)
            )
            mod.register_buffer("inv_freq", inv_freq, persistent=False)
            # Always rebuild rotary cache in float32 (never bf16, which quantizes inv_freq to 7 bits).
            mod._set_cos_sin_cache(mod.max_position_embeddings, device=device, dtype=torch.float32)
        elif hasattr(mod, "inv_freq") and hasattr(mod, "rope_init_fn") and hasattr(mod, "config"):
            inv_buf = getattr(mod, "inv_freq", None)
            if torch.is_tensor(inv_buf) and (
                (not torch.isfinite(inv_buf.float()).all()) or inv_buf.float().abs().max().item() == 0.0
            ):
                inv_freq, attn_scale = mod.rope_init_fn(mod.config, device=device)
                mod.register_buffer("inv_freq", inv_freq.to(device=device), persistent=False)
                if hasattr(mod, "attention_scaling"):
                    mod.attention_scaling = attn_scale

    cls_name = type(model).__name__
    if cls_name in ("MiniCPMForCausalLM", "MaincoderForCausalLM") and not getattr(
        model, "_nothingup_cache_patched", False
    ):
        orig_fwd = model.forward

        @functools.wraps(orig_fwd)
        def _compat_fwd(*args: Any, **kwargs: Any):
            if "cache" in kwargs and kwargs.get("past_key_values") is None:
                kwargs["past_key_values"] = kwargs.pop("cache")
            if (
                cls_name == "MiniCPMForCausalLM"
                and kwargs.get("use_cache", getattr(model.config, "use_cache", False))
                and kwargs.get("past_key_values") is None
            ):
                kwargs["past_key_values"] = DynamicCache()
            return orig_fwd(*args, **kwargs)

        model.forward = _compat_fwd  # type: ignore[method-assign]
        if cls_name == "MiniCPMForCausalLM" and hasattr(model, "prepare_inputs_for_generation"):
            orig_prep = model.prepare_inputs_for_generation

            @functools.wraps(orig_prep)
            def _compat_prep(*args: Any, **kwargs: Any):
                if "cache" in kwargs and kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = kwargs.pop("cache")
                out = orig_prep(*args, **kwargs)
                ids = out.get("input_ids")
                pids = out.get("position_ids")
                if torch.is_tensor(ids) and torch.is_tensor(pids) and pids.shape[-1] > ids.shape[-1]:
                    out["position_ids"] = pids[:, -ids.shape[-1] :]
                return out

            model.prepare_inputs_for_generation = _compat_prep  # type: ignore[method-assign]
        model._nothingup_cache_patched = True  # type: ignore[attr-defined]
    return model


def install_fast_cpu_depthwise_conv1d() -> bool:
    """Install an idempotent `.unfold()` fast path on `F.conv1d` for CPU depthwise convolutions.

    Targets `groups == C_in`, `weight.shape[1] == 1`, `stride == 1`, `dilation == 1` on CPU,
    which dominates runtime for Gated DeltaNet (`GPTExt` / `olmicro`) and short-conv (`LFM2.5`)
    on Apple Silicon CPU (~30x faster than ATen's generic CPU depthwise `conv1d` loop).

    Returns True if the patch was newly installed, False if already active.
    """
    global _FAST_CONV1D_INSTALLED
    if _FAST_CONV1D_INSTALLED:
        return False

    def _fast_conv1d(
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        stride: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] | str = 0,
        dilation: int | tuple[int, ...] = 1,
        groups: int = 1,
    ) -> torch.Tensor:
        if (
            input.device.type != "cpu"
            or input.ndim != 3
            or weight.ndim != 3
            or weight.shape[1] != 1
            or groups != input.shape[1]
            or weight.shape[0] != input.shape[1]
        ):
            return _ORIG_CONV1D(input, weight, bias, stride, padding, dilation, groups)

        s = stride[0] if isinstance(stride, (tuple, list)) else stride
        d = dilation[0] if isinstance(dilation, (tuple, list)) else dilation
        if s != 1 or d != 1:
            return _ORIG_CONV1D(input, weight, bias, stride, padding, dilation, groups)

        if isinstance(padding, str):
            if padding == "valid":
                pad = 0
            else:
                return _ORIG_CONV1D(input, weight, bias, stride, padding, dilation, groups)
        elif isinstance(padding, (tuple, list)):
            pad = int(padding[0])
        else:
            pad = int(padding)

        if pad < 0 or input.dtype != weight.dtype or (bias is not None and bias.dtype != input.dtype):
            return _ORIG_CONV1D(input, weight, bias, stride, padding, dilation, groups)

        _, c_in, _ = input.shape
        k = weight.shape[2]
        xp = F.pad(input, (pad, pad)) if pad > 0 else input
        if xp.shape[2] < k:
            return _ORIG_CONV1D(input, weight, bias, stride, padding, dilation, groups)

        if k == 1:
            out = xp * weight.reshape(1, c_in, 1)
        else:
            # Zero-copy strided window view: (B, C, L_out, K)
            wins = xp.unfold(2, k, 1)
            wf = weight.reshape(1, c_in, 1, k)
            out = (wins * wf).sum(dim=-1)

        if bias is not None:
            out = out + bias.reshape(1, c_in, 1)
        return out

    F.conv1d = _fast_conv1d
    _FAST_CONV1D_INSTALLED = True
    return True


def _find_transformer_layers(model: Any) -> list[nn.Module]:
    """Discover ordered decoder blocks across `GPTExt` and heterogeneous HuggingFace architectures."""
    # Nothing Up GPTExt (handles shared/looped layers via .stack())
    if hasattr(model, "stack") and callable(model.stack):
        return list(model.stack())
    # GPTExt-like mocks
    if hasattr(model, "blocks") and isinstance(model.blocks, (nn.ModuleList, list, tuple)):
        return list(model.blocks)

    # Multimodal Gemma3 / Qwen3.5 wrapper (`model.language_model[.model].layers` or `model.model.language_model.layers`)
    lm = getattr(model, "language_model", None)
    if lm is not None:
        lm_inner = getattr(lm, "model", None)
        if lm_inner is not None and hasattr(lm_inner, "layers"):
            return list(lm_inner.layers)
        if hasattr(lm, "layers"):
            return list(lm.layers)

    # Llama / Qwen2 / Qwen3 / Qwen3.5 / Gemma3 / Granite / Granite-H / LFM2 / FalconH1 / Olmicro
    inner = getattr(model, "model", None)
    if inner is not None:
        if hasattr(inner, "layers"):
            return list(inner.layers)
        inner_lm = getattr(inner, "language_model", None)
        if inner_lm is not None and hasattr(inner_lm, "layers"):
            return list(inner_lm.layers)

    # GPT-2
    transformer = getattr(model, "transformer", None)
    if transformer is not None and hasattr(transformer, "h"):
        return list(transformer.h)

    # GPT-NeoX / Pythia
    neox = getattr(model, "gpt_neox", None)
    if neox is not None and hasattr(neox, "layers"):
        return list(neox.layers)

    # Mamba (pure SSM)
    backbone = getattr(model, "backbone", None)
    if backbone is not None and hasattr(backbone, "layers"):
        return list(backbone.layers)

    # Fallback direct `.layers`
    if hasattr(model, "layers") and isinstance(model.layers, (nn.ModuleList, list, tuple)):
        return list(model.layers)

    return []


def _is_conv1d_module(mod: nn.Module) -> bool:
    """Detect HuggingFace GPT-2 `Conv1D` (stores weight transposed as `(in_features, out_features)`)."""
    return type(mod).__name__ == "Conv1D" or (hasattr(mod, "nf") and not isinstance(mod, nn.Linear))


def _proj_dims(mod: nn.Module) -> tuple[int, int, bool] | None:
    """Return `(in_features, out_features, is_conv1d)` for a linear or GPT-2 Conv1D projection."""
    weight = getattr(mod, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return None
    if _is_conv1d_module(mod):
        return int(weight.shape[0]), int(weight.shape[1]), True
    return int(weight.shape[1]), int(weight.shape[0]), False


def _infer_heads_from_parent(parent: Any, in_features: int, config: Any = None) -> tuple[int, int] | None:
    """Infer `(num_heads, head_dim)` for a mixer/attention submodule without confusing kv_heads."""
    n_heads = None
    for attr in ("num_heads", "n_heads", "num_attention_heads", "n_head", "num_v_heads", "H"):
        val = getattr(parent, attr, None)
        if isinstance(val, int) and val > 0:
            n_heads = val
            break
    if n_heads is None and config is not None:
        text_cfg = getattr(config, "text_config", None) or config
        for cfg_obj in (text_cfg, config):
            for attr in ("num_attention_heads", "n_head", "num_heads", "num_v_heads", "linear_num_value_heads"):
                val = getattr(cfg_obj, attr, None)
                if isinstance(val, int) and val > 0:
                    n_heads = val
                    break
            if n_heads is not None:
                break

    head_dim = None
    for attr in ("head_dim", "head_v_dim", "headdim", "head_size", "D", "P"):
        val = getattr(parent, attr, None)
        if isinstance(val, int) and val > 0:
            head_dim = val
            break

    if n_heads is not None and head_dim is not None and n_heads * head_dim == in_features:
        return n_heads, head_dim
    if n_heads is not None and in_features % n_heads == 0:
        return n_heads, in_features // n_heads
    if head_dim is not None and in_features % head_dim == 0:
        return in_features // head_dim, head_dim
    return None


def _find_head_proj(layer: nn.Module, config: Any = None) -> tuple[nn.Module, int, int, bool] | None:
    """Discover per-layer head output projection `(proj_module, num_heads, head_dim, is_conv1d)`.

    Checks verified `GPTExt` `Block` attributes first (`attn.proj`, `delta.out_proj`, `gdn2.out_proj`,
    `log_linear.out_proj`, `ssm.out_proj`), then standard HuggingFace attention / linear-mixer paths.
    """
    # 1. Nothing Up GPTExt Block attributes (verified against gpt_torch_ext.py / _layers.py / _ssm*.py)
    gpt_attn = getattr(layer, "attn", None)
    if gpt_attn is not None and hasattr(gpt_attn, "proj") and hasattr(gpt_attn, "heads"):
        dims = _proj_dims(gpt_attn.proj)
        h = int(gpt_attn.heads)
        d = int(getattr(gpt_attn, "head_dim", dims[0] // h if dims else 0))
        if dims is not None and h > 0 and d > 0 and h * d == dims[0]:
            return gpt_attn.proj, h, d, dims[2]

    for ssm_attr, h_attr, d_attr in (
        ("delta", "H", "D"),
        ("gdn2", "H", "D"),
        ("log_linear", "H", "D"),
        ("ssm", "H", "P"),
    ):
        sub = getattr(layer, ssm_attr, None)
        if sub is not None and hasattr(sub, "out_proj") and hasattr(sub, h_attr):
            dims = _proj_dims(sub.out_proj)
            h = int(getattr(sub, h_attr))
            d = int(getattr(sub, d_attr, dims[0] // h if dims else 0))
            if dims is not None and h > 0 and d > 0 and h * d == dims[0]:
                return sub.out_proj, h, d, dims[2]

    # 2. HuggingFace attention & linear-mixer projections
    candidates = (
        ("self_attn", "o_proj"),      # Llama, Qwen2/3, Gemma3, Granite, FalconH1, Olmicro
        ("self_attn", "out_proj"),    # LiquidAI LFM2 / LFM2.5
        ("attn", "c_proj"),           # GPT-2 (Conv1D)
        ("attn", "o_proj"),
        ("attn", "out_proj"),
        ("attention", "dense"),       # GPT-NeoX / Pythia
        ("attention", "o_proj"),
        ("linear_attn", "out_proj"),  # Olmicro / Qwen3-Next GDN
        ("deltanet", "o_proj"),
        ("deltanet", "out_proj"),
        ("mixer", "o_proj"),          # Granite-H / Falcon-H1 / Mamba
        ("mixer", "out_proj"),
        ("mamba", "out_proj"),
    )
    for parent_name, proj_name in candidates:
        parent = getattr(layer, parent_name, None)
        if parent is None:
            continue
        proj = getattr(parent, proj_name, None)
        if proj is None:
            continue
        dims = _proj_dims(proj)
        if dims is None:
            continue
        in_f, _, is_c1d = dims
        hd = _infer_heads_from_parent(parent, in_f, config=config)
        if hd is not None:
            return proj, hd[0], hd[1], is_c1d

    return None


def _discover_attn_layer_indices(model: Any, layers: list[nn.Module], is_hf: bool) -> list[int]:
    """Identify layer indices that expose softmax attention patterns (empty for pure SSMs)."""
    if not is_hf and hasattr(model, "attention_layers") and callable(model.attention_layers):
        return [int(i) for i in model.attention_layers()]

    indices: list[int] = []
    for idx, layer in enumerate(layers):
        if not is_hf:
            if getattr(layer, "attn", None) is not None:
                indices.append(idx)
            continue
        if any(getattr(layer, name, None) is not None for name in ("self_attn", "attn", "attention")):
            indices.append(idx)
    return indices


class _HFTokenizerWrapper:
    """Lightweight tokenizer wrapper matching Nothing Up's `.encode/.decode/.eos_id` interface."""

    def __init__(self, raw: Any):
        self.raw = raw
        self.eos_id: int | None = getattr(raw, "eos_token_id", None)
        self.bos_id: int | None = getattr(raw, "bos_token_id", None)
        vs = getattr(raw, "vocab_size", None)
        self.vocab_size: int = int(vs if vs is not None else len(raw))

    def encode(self, text: str) -> list[int]:
        bos_tok = getattr(self.raw, "bos_token", None)
        add_special = bool(
            isinstance(bos_tok, str) and bos_tok and not text.startswith(bos_tok)
        )
        return [int(i) for i in self.raw.encode(text, add_special_tokens=add_special)]

    def decode(self, ids: list[int]) -> str:
        return str(self.raw.decode([int(i) for i in ids], skip_special_tokens=False))

    def format_chat(self, prompt: str) -> str:
        apply_tmpl = getattr(self.raw, "apply_chat_template", None)
        if callable(apply_tmpl) and getattr(self.raw, "chat_template", None):
            msgs = [{"role": "user", "content": prompt}]
            try:
                return str(
                    apply_tmpl(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            except TypeError:
                try:
                    return str(
                        apply_tmpl(
                            msgs,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
                except Exception:  # noqa: BLE001
                    pass
            except Exception:  # noqa: BLE001
                pass
        return prompt


def _load_local_tokeniser(tokenizer_path: str | Path) -> Any:
    """Load a Nothing Up byte-BPE or SentencePiece tokeniser directory."""
    d = Path(tokenizer_path)
    if (d / "tokenizer.json").exists():
        from nothingup.corpus.tokeniser_bpe import load_byte_bpe

        return load_byte_bpe(d)
    if (d / "spm.model").exists():
        import sentencepiece as spm

        from nothingup.corpus.tokeniser import Tokeniser

        sp = spm.SentencePieceProcessor(model_file=str(d / "spm.model"))
        return Tokeniser(d.name, d, sp)
    raise FileNotFoundError(f"No tokenizer.json or spm.model found in {d}")


def _infer_width(model: Any, is_hf: bool) -> int:
    if not is_hf:
        cfg = getattr(model, "cfg", None)
        if cfg is not None and hasattr(cfg, "width"):
            return int(cfg.width)
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", None)
        for cfg_obj in (text_cfg, cfg):
            if cfg_obj is None:
                continue
            for attr in ("hidden_size", "n_embd", "d_model", "width"):
                val = getattr(cfg_obj, attr, None)
                if isinstance(val, int) and val > 0:
                    return val
    # Fallback to output embedding matrix width
    if hasattr(model, "output_weight") and callable(model.output_weight):
        return int(model.output_weight().shape[-1])
    if hasattr(model, "get_output_embeddings") and callable(model.get_output_embeddings):
        emb = model.get_output_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return int(emb.weight.shape[-1])
    raise ValueError(f"Could not infer hidden width for model {type(model).__name__}")


def _sample_next_token(
    logits: np.ndarray,
    temp: float,
    rng: np.random.Generator,
    top_p: float = 0.95,
    written: list[int] | None = None,
    rep_penalty: float = 1.08,
) -> int:
    if temp <= 0.0:
        return int(np.argmax(logits))
    z = logits.astype(np.float64)
    if written and rep_penalty > 1.0:
        uniq = set(written)
        for tid in uniq:
            if 0 <= tid < len(z):
                z[tid] = z[tid] / rep_penalty if z[tid] > 0 else z[tid] * rep_penalty
    z = z / float(temp)
    z = z - float(np.max(z))
    order = np.argsort(-z)
    zs = z[order]
    probs = np.exp(zs)
    probs /= float(np.sum(probs))
    if 0.0 < top_p < 1.0:
        keep = (np.cumsum(probs) - probs) < top_p
        keep[0] = True
        probs = np.where(keep, probs, 0.0)
        probs /= float(np.sum(probs))
    choice = int(rng.choice(len(probs), p=probs))
    return int(order[choice])


class UniversalModelAdapter:
    """Unified PyTorch inference, steering, hidden-state, attention, DLA & head-ablation adapter."""

    def __init__(
        self,
        model: Any,
        tok: Any,
        *,
        is_hf: bool,
        use_chat: bool = False,
        max_ctx: int = 2048,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.tok = tok
        self.is_hf = bool(is_hf)
        self.use_chat = bool(use_chat)
        self.max_ctx = max(1, int(max_ctx))
        if device is not None:
            self.device = device
        elif hasattr(model, "device") and isinstance(model.device, torch.device):
            self.device = model.device
        else:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")

        self._layers = _find_transformer_layers(model)
        self.n_layers = int(model.depth()) if (not is_hf and hasattr(model, "depth")) else len(self._layers)
        self.width = _infer_width(model, is_hf=self.is_hf)
        self.attn_layer_indices = _discover_attn_layer_indices(model, self._layers, is_hf=self.is_hf)
        self._config = getattr(model, "config", None)
        self.model.eval()

    @classmethod
    def from_gpt_ext(cls, model: Any, tok: Any, *, max_ctx: int = 2048) -> UniversalModelAdapter:
        """Wrap an existing Nothing Up PyTorch `GPTExt` model and tokeniser."""
        dev = getattr(model, "device", None)
        if not isinstance(dev, torch.device):
            try:
                dev = next(model.parameters()).device
            except StopIteration:
                dev = torch.device("cpu")
        if dev.type == "cpu":
            install_fast_cpu_depthwise_conv1d()
        return cls(model, tok, is_hf=False, use_chat=False, max_ctx=max_ctx, device=dev)

    @classmethod
    def from_hf(
        cls,
        repo_or_path: str,
        *,
        local_files_only: bool = True,
        device: str = "cpu",
        use_chat: bool = False,
        max_ctx: int = 2048,
        trust_remote_code: bool = False,
        revision: str | None = None,
    ) -> UniversalModelAdapter:
        """Load any cached or remote HuggingFace `AutoModelForCausalLM` into the unified adapter."""
        dev = torch.device(device)
        if dev.type == "cpu":
            install_fast_cpu_depthwise_conv1d()

        if trust_remote_code:
            install_transformers5_remote_code_shims()

        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok_kw: dict[str, Any] = {
            "local_files_only": local_files_only,
            "trust_remote_code": trust_remote_code,
        }
        if revision:
            tok_kw["revision"] = str(revision)
        raw_tok = AutoTokenizer.from_pretrained(repo_or_path, **tok_kw)
        tok = _HFTokenizerWrapper(raw_tok)

        dt = torch.bfloat16 if dev.type in ("mps", "cuda") else torch.float32
        load_kw: dict[str, Any] = {
            "local_files_only": local_files_only,
            "dtype": dt,
            "trust_remote_code": trust_remote_code,
        }
        if revision:
            load_kw["revision"] = str(revision)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                repo_or_path,
                attn_implementation="eager",
                **load_kw,
            )
        except TypeError:
            # Older transformers versions expect `torch_dtype` instead of `dtype`.
            load_kw.pop("dtype", None)
            load_kw["torch_dtype"] = dt
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    repo_or_path,
                    attn_implementation="eager",
                    **load_kw,
                )
            except (ValueError, TypeError, KeyError, NotImplementedError):
                model = AutoModelForCausalLM.from_pretrained(repo_or_path, **load_kw)
        except (ValueError, KeyError, NotImplementedError):
            # Hybrid / pure-SSM configs (e.g., Mamba) may reject `attn_implementation="eager"`.
            model = AutoModelForCausalLM.from_pretrained(repo_or_path, **load_kw)

        try:
            model = model.to(dev)
            if trust_remote_code:
                patch_legacy_remote_model(model, device=dev, dtype=dt)
            model.eval()
            if dev.type == "mps":
                with torch.inference_mode():
                    t_chk = torch.tensor([[1, 2]], dtype=torch.long, device=dev)
                    out_chk = model(input_ids=t_chk, attention_mask=torch.ones_like(t_chk), use_cache=False)
                    lg_chk = out_chk.logits if hasattr(out_chk, "logits") else out_chk[0]
                    if not torch.isfinite(lg_chk.float()).all():
                        raise RuntimeError("Non-finite logits on MPS bfloat16")
        except Exception as exc:  # noqa: BLE001
            if dev.type == "mps":
                print(f"    [from_hf mps->cpu fallback] {repo_or_path}: {type(exc).__name__}: {exc}", flush=True)
                dev = torch.device("cpu")
                install_fast_cpu_depthwise_conv1d()
                model = model.to(device=dev, dtype=torch.float32)
                if trust_remote_code:
                    patch_legacy_remote_model(model, device=dev, dtype=torch.float32)
                model.eval()
            else:
                raise
        return cls(model, tok, is_hf=True, use_chat=use_chat, max_ctx=max_ctx, device=dev)

    @classmethod
    def from_ned_kelly_checkpoint(
        cls,
        ckpt_dir: str | Path,
        weights_name: str,
        tokenizer_path: str | Path,
        *,
        max_ctx: int = 2048,
        device: str = "cpu",
    ) -> UniversalModelAdapter:
        """Load a Nothing Up Ned Kelly checkpoint (`op70-soup`, `c12:rlvr`, etc.) in one call."""
        dev = torch.device(device)
        if dev.type == "cpu":
            install_fast_cpu_depthwise_conv1d()

        from nothingup.kernel.models import registry
        from nothingup.kernel.step_torch import load_flat, set_state, split_state

        cdir = Path(ckpt_dir)
        spec_path = cdir / "spec.json"
        if not spec_path.exists():
            raise FileNotFoundError(f"Checkpoint spec.json not found in {cdir}")
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        m = spec["model"]
        tok = _load_local_tokeniser(tokenizer_path)
        vocab = int((spec.get("tokeniser") or {}).get("vocab") or getattr(tok, "vocab_size", 32768))
        preset = str(m.get("preset") or "100m")
        ctx_len = int(m.get("context") or max_ctx)
        model = registry.build(
            m.get("family", "gpt"),
            preset,
            vocab,
            ctx_len,
            m.get("positions", "rope"),
            backend="torch",
            kv_heads=int(m.get("kv_heads") or 0),
            layers=m.get("layers"),
            width=m.get("width"),
            heads=m.get("heads"),
            **registry.hull_switches(m),
        )
        flat = load_flat(cdir / weights_name)
        weights, state = split_state(model, flat)
        tensor_weights = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in weights.items()}
        model.load_state_dict(tensor_weights, strict=False)
        if state:
            set_state(model, state)
        model = model.to(dev)
        model.eval()
        return cls(model, tok, is_hf=False, use_chat=False, max_ctx=max_ctx, device=dev)

    # ------------------------------------------------------------------ Tokenisation

    def encode(self, text: str) -> list[int]:
        return [int(i) for i in self.tok.encode(text)]

    def decode(self, ids: list[int]) -> str:
        return str(self.tok.decode([int(i) for i in ids]))

    def _prepare_ids(self, ids: list[int]) -> list[int]:
        trimmed = [int(i) for i in ids[-self.max_ctx :]]
        return trimmed if trimmed else [0]

    def _steer_tensor(self, vec: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(vec, torch.Tensor):
            return vec.detach().to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(vec, dtype=torch.float32, device=self.device)

    def _make_steer_hook(self, vec: torch.Tensor):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if isinstance(out, tuple):
                h0 = out[0]
                return (h0 + vec.to(device=h0.device, dtype=h0.dtype),) + out[1:]
            return out + vec.to(device=out.device, dtype=out.dtype)

        return _hook

    def _forward_logits_tensor(
        self,
        t: torch.Tensor,
        *,
        steer: tuple[int, np.ndarray | torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run a forward pass returning `(1, T, vocab)` FP32 logits with optional residual steering."""
        if not self.is_hf:
            if steer is not None and hasattr(self.model, "forward_steered"):
                out = self.model.forward_steered(t, int(steer[0]), self._steer_tensor(steer[1]))
            else:
                out = self.model(t)
            if isinstance(out, tuple):
                out = out[0]
            return out.float()

        handle = None
        try:
            if steer is not None:
                layer_idx = int(steer[0])
                if 0 <= layer_idx < len(self._layers):
                    vec = self._steer_tensor(steer[1])
                    handle = self._layers[layer_idx].register_forward_hook(self._make_steer_hook(vec))
            attn_mask = torch.ones_like(t)
            try:
                out = self.model(input_ids=t, attention_mask=attn_mask, use_cache=False)
            except TypeError:
                try:
                    out = self.model(input_ids=t, use_cache=False)
                except TypeError:
                    out = self.model(input_ids=t)
            logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, tuple) else out)
            return logits.float()
        finally:
            if handle is not None:
                handle.remove()

    # ------------------------------------------------------------------ Core Inference

    @torch.no_grad()
    def logits(self, ids: list[int], *, steer: tuple[int, np.ndarray] | None = None) -> np.ndarray:
        """Return final-position FP32 logits `(vocab,)`."""
        seq = self._prepare_ids(ids)
        t = torch.tensor([seq], dtype=torch.long, device=self.device)
        out = self._forward_logits_tensor(t, steer=steer)
        return out[0, -1].detach().cpu().numpy().astype(np.float32, copy=False)

    @torch.no_grad()
    def seq_logprobs(self, ids: list[int], *, steer: tuple[int, np.ndarray] | None = None) -> np.ndarray:
        """Return per-position next-token log-probabilities `(len(seq)-1,)` for computing perplexity/NLL."""
        seq = self._prepare_ids(ids)
        if len(seq) < 2:
            return np.zeros((0,), dtype=np.float32)
        t = torch.tensor([seq], dtype=torch.long, device=self.device)
        logits = self._forward_logits_tensor(t, steer=steer)[0, :-1]  # (T-1, V)
        logp = F.log_softmax(logits, dim=-1)
        targets = torch.tensor(seq[1:], dtype=torch.long, device=self.device)
        gathered = logp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        return gathered.detach().cpu().numpy().astype(np.float32, copy=False)

    @torch.no_grad()
    def hidden_seq(self, ids: list[int]) -> list[np.ndarray]:
        """Return per-layer full-sequence FP32 residual vectors `[(T, width), ...]` (length = n_layers)."""
        seq = self._prepare_ids(ids)
        t = torch.tensor([seq], dtype=torch.long, device=self.device)
        if not self.is_hf and hasattr(self.model, "hidden"):
            layers = self.model.hidden(t)
            return [h[0].detach().float().cpu().numpy() for h in layers]

        captured: list[np.ndarray] = []
        handles = []
        try:
            for layer in self._layers:
                def _cap(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    captured.append(h[0].detach().float().cpu().numpy())

                handles.append(layer.register_forward_hook(_cap))
            try:
                self.model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False)
            except TypeError:
                try:
                    self.model(input_ids=t, use_cache=False)
                except TypeError:
                    self.model(input_ids=t)
        finally:
            for hdl in handles:
                hdl.remove()
        return captured

    @torch.no_grad()
    def hidden(self, ids: list[int]) -> list[np.ndarray]:
        """Return per-layer last-token FP32 residual vectors `[(width,), ...]` (length = n_layers)."""
        return [h[-1] for h in self.hidden_seq(ids)]

    @torch.no_grad()
    def apply_final_norm(self, h: np.ndarray) -> np.ndarray:
        """Apply the model's final LayerNorm / RMSNorm to a hidden vector before unembedding."""
        norm_mod = None
        for path in (("norm",), ("model", "norm"), ("transformer", "ln_f"), ("gpt_neox", "final_layer_norm"), ("backbone", "norm_f")):
            cur: Any = self.model
            for attr in path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    break
            if isinstance(cur, nn.Module):
                norm_mod = cur
                break
        if norm_mod is None:
            return np.asarray(h, dtype=np.float32)
        t = torch.as_tensor(h, dtype=torch.float32, device=self.device)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        try:
            ref_p = next(norm_mod.parameters(), None)
            if ref_p is not None:
                t = t.to(dtype=ref_p.dtype, device=ref_p.device)
            out = norm_mod(t)
        except Exception:  # noqa: BLE001
            return np.asarray(h, dtype=np.float32)
        return out[0].detach().float().cpu().numpy().astype(np.float32, copy=False)

    @torch.no_grad()
    def unembed_weight(self) -> np.ndarray:
        """Return output unembedding matrix `(vocab, width)` as FP32 NumPy (tied or untied)."""
        if not self.is_hf and hasattr(self.model, "output_weight"):
            return self.model.output_weight().detach().float().cpu().numpy()
        if hasattr(self.model, "get_output_embeddings"):
            emb = self.model.get_output_embeddings()
            if emb is not None and hasattr(emb, "weight"):
                return emb.weight.detach().float().cpu().numpy()
        if hasattr(self.model, "lm_head") and hasattr(self.model.lm_head, "weight"):
            return self.model.lm_head.weight.detach().float().cpu().numpy()
        raise ValueError(f"Could not locate unembedding weight on {type(self.model).__name__}")

    # ------------------------------------------------------------------ Attention & Head Probes

    @torch.no_grad()
    def attention_patterns(self, ids: list[int]) -> list[tuple[int, np.ndarray]]:
        """Return `[(layer_idx, attn_H_T_T_fp32), ...]` for every full-attention layer.

        Returns `[]` cleanly on pure SSM models (Mamba) or configs that do not emit attentions.
        """
        seq = self._prepare_ids(ids)
        t = torch.tensor([seq], dtype=torch.long, device=self.device)
        if not self.is_hf:
            if not (hasattr(self.model, "attention_layers") and hasattr(self.model, "attention_patterns")):
                return []
            idxs = [int(i) for i in self.model.attention_layers()]
            pats = self.model.attention_patterns(t)
            out: list[tuple[int, np.ndarray]] = []
            for li, pat in zip(idxs, pats, strict=False):
                if isinstance(pat, torch.Tensor) and pat.ndim == 4:
                    out.append((li, pat[0].detach().float().cpu().numpy()))
            return out

        if not self.attn_layer_indices:
            return []

        try:
            res = self.model(input_ids=t, attention_mask=torch.ones_like(t), output_attentions=True, use_cache=False)
        except (TypeError, ValueError, RuntimeError, NotImplementedError):
            try:
                res = self.model(input_ids=t, output_attentions=True, use_cache=False)
            except (TypeError, ValueError, RuntimeError, NotImplementedError):
                return []

        attns = getattr(res, "attentions", None)
        if not attns:
            return []

        out = []
        if len(attns) == self.n_layers:
            for li, att in enumerate(attns):
                if isinstance(att, torch.Tensor) and att.ndim == 4:
                    out.append((li, att[0].detach().float().cpu().numpy()))
        elif len(attns) == len(self.attn_layer_indices):
            for li, att in zip(self.attn_layer_indices, attns, strict=False):
                if isinstance(att, torch.Tensor) and att.ndim == 4:
                    out.append((li, att[0].detach().float().cpu().numpy()))
        else:
            attn_idx_ptr = 0
            for att in attns:
                if isinstance(att, torch.Tensor) and att.ndim == 4:
                    li = self.attn_layer_indices[attn_idx_ptr] if attn_idx_ptr < len(self.attn_layer_indices) else attn_idx_ptr
                    out.append((li, att[0].detach().float().cpu().numpy()))
                    attn_idx_ptr += 1
        return out

    @torch.no_grad()
    def head_outputs_last(self, ids: list[int]) -> list[tuple[int, np.ndarray]]:
        """Return `[(layer_idx, writes_H_width_fp32), ...]` — each head's additive write `z_h @ W_O[h]`
        at the final token position (pre-`proj` / `o_proj` / `c_proj` / `dense` slice projected through its output slice).

        Covers BOTH full-attention and linear-mixer layers wherever an output projection exists.
        """
        seq = self._prepare_ids(ids)
        t = torch.tensor([seq], dtype=torch.long, device=self.device)

        # Map each unique projection module id to the ordered list of unrolled layer indices calling it
        # (handles GPTExt share/loop cleanly without double-registering hooks).
        by_mod_id: dict[int, tuple[nn.Module, list[tuple[int, int, int, bool]]]] = {}
        for li, layer in enumerate(self._layers):
            info = _find_head_proj(layer, config=self._config)
            if info is None:
                continue
            proj, h, d, is_c1d = info
            entry = by_mod_id.get(id(proj))
            if entry is None:
                by_mod_id[id(proj)] = (proj, [(li, h, d, is_c1d)])
            else:
                entry[1].append((li, h, d, is_c1d))

        if not by_mod_id:
            return []

        results: dict[int, np.ndarray] = {}
        handles = []
        call_counts: dict[int, int] = {mid: 0 for mid in by_mod_id}

        try:
            for mid, (proj, entries) in by_mod_id.items():
                def _pre_hook(mod: nn.Module, inp: tuple[Any, ...], _mid: int = mid, _entries: list = entries) -> None:
                    if not inp or not isinstance(inp[0], torch.Tensor):
                        return
                    call_i = call_counts[_mid]
                    call_counts[_mid] = call_i + 1
                    if call_i >= len(_entries):
                        return
                    li, h, d, is_c1d = _entries[call_i]
                    x_last = inp[0][0, -1].detach().float()  # (H*D,)
                    if x_last.numel() != h * d:
                        return
                    z = x_last.reshape(h, d)
                    w = mod.weight.detach().float()
                    if is_c1d:
                        # GPT-2 Conv1D weight shape is (H*D, width)
                        w_blocks = w.reshape(h, d, -1)
                        writes = torch.einsum("hd,hdc->hc", z, w_blocks)
                    else:
                        # nn.Linear weight shape is (width, H*D)
                        w_blocks = w.reshape(-1, h, d)
                        writes = torch.einsum("hd,chd->hc", z, w_blocks)
                    results[li] = writes.cpu().numpy().astype(np.float32, copy=False)

                handles.append(proj.register_forward_pre_hook(_pre_hook))

            if not self.is_hf:
                out = self.model(t)
                _ = out[0] if isinstance(out, tuple) else out
            else:
                try:
                    self.model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False)
                except TypeError:
                    try:
                        self.model(input_ids=t, use_cache=False)
                    except TypeError:
                        self.model(input_ids=t)
        finally:
            for hdl in handles:
                hdl.remove()

        return [(li, results[li]) for li in sorted(results)]

    @torch.no_grad()
    def logits_with_head_ablated(self, ids: list[int], layer_idx: int, head_idx: int) -> np.ndarray:
        """Zero-ablate `(layer_idx, head_idx)` before its output projection and return final-position FP32 logits."""
        li = int(layer_idx)
        hi = int(head_idx)
        if not (0 <= li < len(self._layers)):
            return self.logits(ids)
        target_info = _find_head_proj(self._layers[li], config=self._config)
        if target_info is None:
            return self.logits(ids)
        proj, h, d, _ = target_info
        if not (0 <= hi < h):
            return self.logits(ids)

        # Count how many earlier unrolled layers share the exact same projection module (GPTExt share/loop)
        target_call_idx = sum(
            1
            for earlier_li in range(li)
            if (info := _find_head_proj(self._layers[earlier_li], config=self._config)) is not None and info[0] is proj
        )
        seen_calls = 0

        def _ablate_hook(_mod: nn.Module, inp: tuple[Any, ...]) -> tuple[Any, ...] | None:
            nonlocal seen_calls
            call_i = seen_calls
            seen_calls += 1
            if call_i != target_call_idx or not inp or not isinstance(inp[0], torch.Tensor):
                return None
            x = inp[0].clone()
            x[..., hi * d : (hi + 1) * d] = 0
            return (x,) + inp[1:]

        seq = self._prepare_ids(ids)
        t = torch.tensor([seq], dtype=torch.long, device=self.device)
        handle = proj.register_forward_pre_hook(_ablate_hook)
        try:
            out = self._forward_logits_tensor(t)
            return out[0, -1].detach().cpu().numpy().astype(np.float32, copy=False)
        finally:
            handle.remove()

    # ------------------------------------------------------------------ Generation

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        max_new: int = 32,
        temp: float = 0.0,
        seed: int = 2026,
        steer: tuple[int, np.ndarray] | None = None,
    ) -> str:
        """Generate up to `max_new` tokens with greedy (`temp <= 0`) or nucleus sampling (`temp > 0`).

        Supports residual-stream steering `steer=(layer_idx, vec)` on both `GPTExt` and HF models.
        """
        text_in = prompt
        if self.use_chat and self.is_hf and hasattr(self.tok, "format_chat"):
            text_in = self.tok.format_chat(prompt)

        ids = self.encode(text_in)
        if not ids:
            ids = [0]
        if len(ids) > max(1, self.max_ctx - max_new):
            ids = ids[-max(1, self.max_ctx - max_new) :]

        stop_ids: set[int] = set()
        eos_id = getattr(self.tok, "eos_id", None)
        if isinstance(eos_id, int):
            stop_ids.add(int(eos_id))
        elif isinstance(eos_id, (list, tuple, set)):
            stop_ids.update(int(x) for x in eos_id if x is not None)
        if self.is_hf:
            gen_cfg = getattr(self.model, "generation_config", None)
            gc_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
            if isinstance(gc_eos, int):
                stop_ids.add(int(gc_eos))
            elif isinstance(gc_eos, (list, tuple, set)):
                stop_ids.update(int(x) for x in gc_eos if x is not None)
        rng = np.random.default_rng(int(seed))
        gen: list[int] = []

        if max_new <= 0:
            return ""

        def _decode_generated(out_ids: list[int]) -> str:
            if self.is_hf and hasattr(self.tok, "raw"):
                return str(self.tok.raw.decode([int(i) for i in out_ids], skip_special_tokens=True))
            return self.decode(out_ids)

        # Path 1: Nothing Up GPTExt native KV/SSM incremental cache with steering support
        if not self.is_hf and hasattr(self.model, "new_cache") and hasattr(self.model, "forward_step"):
            cache = self.model.new_cache()
            steer_t = (int(steer[0]), self._steer_tensor(steer[1])) if steer is not None else None
            t_in = torch.tensor([ids], dtype=torch.long, device=self.device)
            logits_t = self.model.forward_step(t_in, cache, steer=steer_t)
            for step_i in range(max_new):
                lg = logits_t[0, -1].detach().float().cpu().numpy()
                nxt = _sample_next_token(lg, temp, rng, written=gen)
                if nxt in stop_ids:
                    break
                gen.append(nxt)
                if step_i + 1 >= max_new:
                    break
                t_nxt = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
                logits_t = self.model.forward_step(t_nxt, cache, steer=steer_t)
            return _decode_generated(gen)

        # Path 2: HuggingFace incremental KV-cache with safe uncached fallback + steering hook
        handle = None
        try:
            if steer is not None:
                layer_idx = int(steer[0])
                if 0 <= layer_idx < len(self._layers):
                    vec = self._steer_tensor(steer[1])
                    handle = self._layers[layer_idx].register_forward_hook(self._make_steer_hook(vec))

            use_kv = "Bolmo" not in type(self.model).__name__
            past = None
            t_in = torch.tensor([ids], dtype=torch.long, device=self.device)
            if use_kv:
                try:
                    out = self.model(input_ids=t_in, attention_mask=torch.ones_like(t_in), use_cache=True)
                    past = getattr(out, "past_key_values", None)
                    logits_t = out.logits if hasattr(out, "logits") else out[0]
                except (TypeError, ValueError, RuntimeError, NotImplementedError, IndexError):
                    use_kv = False
            if not use_kv:
                try:
                    out = self.model(input_ids=t_in, attention_mask=torch.ones_like(t_in), use_cache=False)
                except TypeError:
                    out = self.model(input_ids=t_in)
                logits_t = out.logits if hasattr(out, "logits") else out[0]

            for step_i in range(max_new):
                lg = logits_t[0, -1].detach().float().cpu().numpy()
                nxt = _sample_next_token(lg, temp, rng, written=gen)
                if nxt in stop_ids:
                    break
                gen.append(nxt)
                if step_i + 1 >= max_new:
                    break
                if use_kv and past is not None:
                    try:
                        t_nxt = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
                        out = self.model(input_ids=t_nxt, past_key_values=past, use_cache=True)
                        past = getattr(out, "past_key_values", None)
                        logits_t = out.logits if hasattr(out, "logits") else out[0]
                        continue
                    except (TypeError, ValueError, RuntimeError, NotImplementedError, IndexError):
                        use_kv = False
                seq = (ids + gen)[-self.max_ctx :]
                t_full = torch.tensor([seq], dtype=torch.long, device=self.device)
                try:
                    out = self.model(input_ids=t_full, attention_mask=torch.ones_like(t_full), use_cache=False)
                except TypeError:
                    try:
                        out = self.model(input_ids=t_full, use_cache=False)
                    except TypeError:
                        out = self.model(input_ids=t_full)
                logits_t = out.logits if hasattr(out, "logits") else out[0]
        finally:
            if handle is not None:
                handle.remove()

        return _decode_generated(gen)


__all__ = [
    "UniversalModelAdapter",
    "install_fast_cpu_depthwise_conv1d",
]
