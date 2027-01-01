"""Standard ecosystem export for Thorp 50M and 500M models: HuggingFace Transformers + GGUF v3 + Parity Gate.

Enables running public Thorp releases natively in `transformers`, `vLLM`, `ollama`, `llama.cpp`, `mlx-lm`,
and `lm-evaluation-harness` with verified tokeniser and logit parity against the native Thorp checkpoint.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np
import torch

from nothingup.kernel.models import components, registry
from nothingup.kernel.models.multimodal import build_mmproj_manifest, export_mmproj_gguf

# Standard Jinja2 chat template matching Thorp's marked dialect (<question>/<think>/<tool_call>/<answer>/<end>)
NOTHINGUP_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'user' %}<question>{{ m['content'] }}"
    "{% elif m['role'] == 'tool' %}<tool_response>{{ m['content'] }}</tool_response>"
    "{% elif m['role'] == 'assistant' %}<answer>{{ m['content'] }}<end>"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<answer>{% endif %}"
)


def _refuse_experts(spec: dict, weights: dict[str, np.ndarray], what: str) -> None:
    """Refuse a mixture of experts by name, before anything is written (3 December 2026;
    docs/specs/cuda-architecture-methods-plan-2026-12-03.md, rule 3): the exported model code has one plain feed-forward
    a layer. The weights are read as well as the spec, since a layer may name its own experts in `layout` or
    `ffn_layout`. Learned attention sinks and block attention residuals are refused the same way."""
    m = spec.get("model") or {}
    if m.get("feed_forward") == "moe" or any(".mlp.router." in k or ".mlp.experts." in k for k in weights):
        raise ValueError(
            f"{what} does not build a mixture of experts (model.feed_forward: moe, model.moe): "
            "the exported model code has one feed-forward a layer and no router"
        )
    # (3 December, step 7 of the same plan) latent attention, by the weights it leaves (a layout or a pattern may name
    # it layer by layer, where the spec's top level does not), and the sigmoid gate
    for name, found in (
        ("multi-head latent attention (mixer mla)", any(".attn.kv_down." in k for k in weights)),
        ("sparse attention (model.sparse_attn)", any(".indexer." in k for k in weights)),
        ("the sigmoid attention gate (model.attn_gate: sigmoid)", m.get("attn_gate") == "sigmoid"),
    ):
        if found:
            raise ValueError(f"{what} does not build {name}: the exported model code has no place for it")
    # steps 5 and 6 of the same plan: the exported attention has no sink column, and the exported stack is one
    # residual stream. Either would be written out as a model that reads differently from the ship.
    if m.get("attn_sink") not in (None, False) or any(k.endswith(".sinks") for k in weights):
        raise ValueError(
            f"{what} does not build learned attention sinks (model.attn_sink): the exported attention has no sink"
        )
    if m.get("attn_res") or any(k == "res_f" or k.endswith((".res1", ".res2")) for k in weights):
        raise ValueError(
            f"{what} does not build block attention residuals (model.attn_res): the exported stack is one "
            "residual stream"
        )
    layout = m.get("layout") if isinstance(m.get("layout"), list) else []
    layout_mixers = {str(entry.get("mixer") or "") for entry in layout if isinstance(entry, dict)}
    layout_pos = {str(entry.get("positions") or "") for entry in layout if isinstance(entry, dict)}
    for name, found in (
        ("DeepSeek mHC (model.mhc)", bool(m.get("mhc")) or any(".mhc" in k for k in weights)),
        ("Kimi Delta Attention (mixer kda)", m.get("mixer") == "kda" or "kda" in layout_mixers or any(".beta_proj." in k for k in weights)),
        ("PaTH positions (positions: path)", m.get("positions") == "path" or "path" in layout_pos or any(".w_path." in k for k in weights)),
        ("attention forget gate (attn_forget_gate)", bool(m.get("attn_forget_gate")) or any(bool(e.get("attn_forget_gate")) for e in layout if isinstance(e, dict)) or any(".forget_proj." in k for k in weights)),
        ("GDN-2 (mixer gdn2)", m.get("mixer") == "gdn2" or "gdn2" in layout_mixers or any(".gdn2." in k for k in weights)),
        ("Log-linear attention (mixer log_linear)", m.get("mixer") in ("log_linear", "log_linear_gdn") or bool(layout_mixers & {"log_linear", "log_linear_gdn"}) or any(".log_linear." in k or ".level_proj." in k for k in weights)),
        ("muP scaling (model.mup)", bool(m.get("mup"))),
    ):
        if found:
            raise ValueError(f"{what} does not build {name}: export refused to avoid silently emitting a mismatched model")


def _resolved_cfg(spec: dict, weights: dict[str, np.ndarray]):
    m = spec["model"]
    vocab = int(weights["tok.weight"].shape[0])
    width = int(weights["tok.weight"].shape[1])
    layers = 1 + max(int(k.split(".")[1]) for k in weights if k.startswith("layers."))
    preset = registry.PRESETS.get(str(m.get("preset") or ""), {})
    heads = int(m.get("heads") or preset.get("heads") or 1)
    kv_heads = int(m.get("kv_heads") or heads)
    e = components.ext_switches(m)
    head_dim = int(e.get("head_dim") or width // heads)
    qk_norm = "layers.0.attn.q_norm.weight" in weights
    ffn = m.get("feed_forward", "gelu")
    inter = int(weights["layers.0.mlp.down.weight"].shape[1]) if "layers.0.mlp.down.weight" in weights else 4 * width
    untied = "head.weight" in weights
    return {
        "vocab": vocab,
        "width": width,
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "qk_norm": qk_norm,
        "ffn": ffn,
        "intermediate": inter,
        "context": int(m.get("context", 4096)),
        "rope_base": float(e.get("rope_base", 10000.0)),
        "untied": untied,
        "norm": m.get("norm", "rmsnorm"),
    }


__all__ = [
    "DEFAULT_OSTROM_F16_PATTERNS",
    "build_mmproj_manifest",
    "export_hf_ostrom",
    "export_mmproj_gguf",
    "export_ostrom_q8",
    "export_webgpu_ostrom_q4",
    "is_ostrom_option_a_spec",
    "pack_q8_0",
    "unpack_q8_0",
]


def map_weights_to_hf(weights: dict[str, np.ndarray], info: dict) -> dict[str, np.ndarray]:
    """Map Thorp flat weight dict to standard HuggingFace Llama/Qwen3 state_dict names."""
    H, KV, hd = info["heads"], info["kv_heads"], info["head_dim"]
    out: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": weights["tok.weight"],
        "model.norm.weight": weights["ln_f.weight"],
    }
    if info["untied"]:
        out["lm_head.weight"] = weights["head.weight"]
    for i in range(info["layers"]):
        p = f"layers.{i}"
        hp = f"model.layers.{i}"
        out[f"{hp}.input_layernorm.weight"] = weights[f"{p}.ln1.weight"]
        out[f"{hp}.post_attention_layernorm.weight"] = weights[f"{p}.ln2.weight"]
        if f"{p}.attn.qkv.weight" in weights:
            qkv = weights[f"{p}.attn.qkv.weight"]
            q, k, v = np.split(qkv, [H * hd, (H + KV) * hd], axis=0)
        else:
            q = weights[f"{p}.attn.q_proj.weight"]
            k = weights[f"{p}.attn.k_proj.weight"]
            v = weights[f"{p}.attn.v_proj.weight"]
        out[f"{hp}.self_attn.q_proj.weight"] = np.ascontiguousarray(q)
        out[f"{hp}.self_attn.k_proj.weight"] = np.ascontiguousarray(k)
        out[f"{hp}.self_attn.v_proj.weight"] = np.ascontiguousarray(v)
        out[f"{hp}.self_attn.o_proj.weight"] = weights[f"{p}.attn.proj.weight"]
        if f"{p}.attn.q_norm.weight" in weights:
            out[f"{hp}.self_attn.q_norm.weight"] = weights[f"{p}.attn.q_norm.weight"]
            out[f"{hp}.self_attn.k_norm.weight"] = weights[f"{p}.attn.k_norm.weight"]
        if f"{p}.mlp.gate.weight" in weights:
            out[f"{hp}.mlp.gate_proj.weight"] = weights[f"{p}.mlp.gate.weight"]
        out[f"{hp}.mlp.up_proj.weight"] = weights[f"{p}.mlp.up.weight"]
        out[f"{hp}.mlp.down_proj.weight"] = weights[f"{p}.mlp.down.weight"]
    return out


def export_hf(
    spec: dict,
    weights: dict[str, np.ndarray],
    out_dir: Path,
    *,
    tok=None,
    dtype: str = "bfloat16",
) -> Path:
    """Export an attention/GQA/SwiGLU/RMSNorm Thorp checkpoint as a standard HuggingFace model directory.

    Chooses `Qwen3ForCausalLM` when `qk_norm=True` (native QK-norm support in HF Transformers & llama.cpp!)
    and `LlamaForCausalLM` when `qk_norm=False`.
    """
    from safetensors.torch import save_file

    _refuse_experts(spec, weights, "standard HF Llama/Qwen3 export")  # and sinks and block residuals, by name
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = _resolved_cfg(spec, weights)
    if info["ffn"] != "swiglu" or info["norm"] != "rmsnorm":
        raise ValueError(
            f"standard HF Llama/Qwen3 export requires feed_forward='swiglu' and norm='rmsnorm', "
            f"got {info['ffn']!r}/{info['norm']!r}"
        )
    if any(".ssm." in k or ".delta." in k for k in weights):
        raise ValueError("HF Llama/Qwen3 export only applies to attention/GQA hulls (hybrid SSM/DeltaNet uses custom export)")

    hf_weights = map_weights_to_hf(weights, info)
    t_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    save_file({k: torch.from_numpy(np.asarray(v)).to(t_dtype) for k, v in hf_weights.items()}, str(out_dir / "model.safetensors"))

    model_type = "qwen3" if info["qk_norm"] else "llama"
    arch = "Qwen3ForCausalLM" if info["qk_norm"] else "LlamaForCausalLM"
    eos_id = int(getattr(tok, "eos_id", 2)) if tok is not None else 2
    bos_id = int(getattr(tok, "bos_id", 1)) if tok is not None else 1

    cfg = {
        "architectures": [arch],
        "model_type": model_type,
        "vocab_size": info["vocab"],
        "hidden_size": info["width"],
        "intermediate_size": info["intermediate"],
        "num_hidden_layers": info["layers"],
        "num_attention_heads": info["heads"],
        "num_key_value_heads": info["kv_heads"],
        "head_dim": info["head_dim"],
        "hidden_act": "silu",
        "max_position_embeddings": info["context"],
        "rms_norm_eps": 1e-5,
        "rope_theta": info["rope_base"],
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": not info["untied"],
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "torch_dtype": dtype,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "generation_config.json").write_text(
        json.dumps({"bos_token_id": bos_id, "eos_token_id": eos_id, "do_sample": False}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "chat_template.jinja").write_text(NOTHINGUP_CHAT_TEMPLATE, encoding="utf-8")
    if tok is not None and hasattr(tok, "dir"):
        for fname in ("tokenizer.json", "spm.model"):
            src = Path(tok.dir) / fname
            if src.is_file():
                (out_dir / ("tokenizer.model" if fname == "spm.model" else fname)).write_bytes(src.read_bytes())
        (out_dir / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "bos_token": "<bos>",
                    "eos_token": "<eos>",
                    "unk_token": "<unk>",
                    "chat_template": NOTHINGUP_CHAT_TEMPLATE,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return out_dir


def verify_hf_parity(
    native_model,
    hf_dir: Path,
    prompt_ids: list[list[int]],
    *,
    atol: float = 1e-3,
) -> dict:
    """Load exported HF model via `transformers` and verify exact logit parity against native Thorp model."""
    from transformers import AutoModelForCausalLM

    cfg_path = Path(hf_dir) / "config.json"
    cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    trust_remote = bool(cfg_doc.get("auto_map"))
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(hf_dir), dtype=torch.float32, trust_remote_code=trust_remote
    )
    hf_model.eval()
    native_model.eval()

    max_diff = 0.0
    for seq in prompt_ids:
        t = torch.tensor([seq], dtype=torch.long)
        with torch.no_grad():
            want = native_model(t).float().cpu().numpy()
            got = hf_model(t).logits.float().cpu().numpy()
        diff = float(np.abs(want - got).max())
        max_diff = max(max_diff, diff)
    ok = max_diff <= atol
    if not ok:
        raise AssertionError(f"HF export parity failed: max logit diff {max_diff:.6f} > atol {atol}")
    return {"ok": True, "max_logit_diff": max_diff, "prompts_checked": len(prompt_ids)}


# ---------------------------------------------------------------- Pure-Python GGUF v3 writer (F32 / F16 / Q8_0)

_GGUF_MAGIC = 0x46554747  # "GGUF" little-endian
_GGUF_VERSION = 3
_GGUF_ALIGN = 32
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1
_GGML_TYPE_Q4_0 = 2
_GGML_TYPE_Q8_0 = 8


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _gguf_str(key) + struct.pack("<I", vtype) + payload


def _quantize_q4_0(arr: np.ndarray) -> bytes:
    """Quantize a float32 tensor whose last dim is divisible by 32 into llama.cpp Q4_0 blocks (18 bytes / 32 weights).

    Block layout: 2-byte fp16 scale `d` + 16 packed uint8 bytes where low nibble holds q[0..15]+8
    and high nibble holds q[16..31]+8, matching ggml `block_q4_0` exactly.
    """
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1)
    scales = np.where(amax > 0, amax / 7.0, 0.0).astype(np.float16)
    inv = np.where(scales.astype(np.float32) > 0, 1.0 / scales.astype(np.float32), 0.0)[:, None]
    q = np.clip(np.rint(flat * inv) + 8.0, 0, 15).astype(np.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    s_bytes = scales.view(np.uint8).reshape(-1, 2)
    return np.concatenate([s_bytes, packed], axis=1).tobytes()


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize a float32 tensor whose last dim is divisible by 32 into llama.cpp Q8_0 blocks."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1)
    scales = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float16)
    inv = np.where(scales.astype(np.float32) > 0, 1.0 / scales.astype(np.float32), 0.0)[:, None]
    quants = np.clip(np.rint(flat * inv), -127, 127).astype(np.int8)
    # Interleave per block: 2 bytes fp16 scale + 32 bytes int8 quants = 34 bytes/block
    out = bytearray(flat.shape[0] * 34)
    s_bytes = scales.view(np.uint8).reshape(-1, 2)
    q_bytes = quants.view(np.uint8).reshape(-1, 32)
    combined = np.concatenate([s_bytes, q_bytes], axis=1)
    out[:] = combined.tobytes()
    return bytes(out)


def _gguf_tensor_name(hf_name: str) -> str:
    """Convert HF Llama/Qwen3 tensor name to standard llama.cpp GGUF tensor name."""
    if hf_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf_name == "model.norm.weight":
        return "output_norm.weight"
    if hf_name == "lm_head.weight":
        return "output.weight"
    parts = hf_name.split(".")
    if len(parts) >= 5 and parts[0] == "model" and parts[1] == "layers":
        i = parts[2]
        rest = ".".join(parts[3:])
        mapping = {
            "input_layernorm.weight": f"blk.{i}.attn_norm.weight",
            "post_attention_layernorm.weight": f"blk.{i}.ffn_norm.weight",
            "self_attn.q_proj.weight": f"blk.{i}.attn_q.weight",
            "self_attn.k_proj.weight": f"blk.{i}.attn_k.weight",
            "self_attn.v_proj.weight": f"blk.{i}.attn_v.weight",
            "self_attn.o_proj.weight": f"blk.{i}.attn_output.weight",
            "self_attn.q_norm.weight": f"blk.{i}.attn_q_norm.weight",
            "self_attn.k_norm.weight": f"blk.{i}.attn_k_norm.weight",
            "mlp.gate_proj.weight": f"blk.{i}.ffn_gate.weight",
            "mlp.up_proj.weight": f"blk.{i}.ffn_up.weight",
            "mlp.down_proj.weight": f"blk.{i}.ffn_down.weight",
        }
        if rest in mapping:
            return mapping[rest]
    return hf_name


def export_gguf(
    spec: dict,
    weights: dict[str, np.ndarray],
    out_path: Path,
    *,
    tok=None,
    quant: str = "f16",
) -> Path:
    """Write a valid GGUF v3 binary file (`f32`, `f16`, `q8_0`, or `q4_0`) readable by `llama.cpp` / `ollama`."""
    _refuse_experts(spec, weights, "GGUF export")  # by name, where it died on a missing layers.0.mlp.up.weight
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    info = _resolved_cfg(spec, weights)
    hf_weights = map_weights_to_hf(weights, info)
    arch = "qwen3" if info["qk_norm"] else "llama"

    kvs: list[bytes] = [
        _gguf_kv("general.architecture", _GGUF_TYPE_STRING, _gguf_str(arch)),
        _gguf_kv("general.name", _GGUF_TYPE_STRING, _gguf_str(str(spec.get("name") or "thorp"))),
        _gguf_kv(f"{arch}.context_length", _GGUF_TYPE_UINT32, struct.pack("<I", info["context"])),
        _gguf_kv(f"{arch}.embedding_length", _GGUF_TYPE_UINT32, struct.pack("<I", info["width"])),
        _gguf_kv(f"{arch}.block_count", _GGUF_TYPE_UINT32, struct.pack("<I", info["layers"])),
        _gguf_kv(f"{arch}.feed_forward_length", _GGUF_TYPE_UINT32, struct.pack("<I", info["intermediate"])),
        _gguf_kv(f"{arch}.attention.head_count", _GGUF_TYPE_UINT32, struct.pack("<I", info["heads"])),
        _gguf_kv(f"{arch}.attention.head_count_kv", _GGUF_TYPE_UINT32, struct.pack("<I", info["kv_heads"])),
        _gguf_kv(f"{arch}.attention.key_length", _GGUF_TYPE_UINT32, struct.pack("<I", info["head_dim"])),
        _gguf_kv(f"{arch}.attention.value_length", _GGUF_TYPE_UINT32, struct.pack("<I", info["head_dim"])),
        _gguf_kv(f"{arch}.attention.layer_norm_rms_epsilon", _GGUF_TYPE_FLOAT32, struct.pack("<f", 1e-5)),
        _gguf_kv(f"{arch}.rope.freq_base", _GGUF_TYPE_FLOAT32, struct.pack("<f", info["rope_base"])),
    ]
    if tok is not None:
        piece_list = (
            tok.pieces()
            if hasattr(tok, "pieces")
            else ([tok.sp.id_to_piece(i) for i in range(tok.vocab_size)] if hasattr(tok, "sp") else [])
        )
        if piece_list:
            arr_payload = struct.pack("<IQ", _GGUF_TYPE_STRING, len(piece_list)) + b"".join(_gguf_str(p) for p in piece_list)
            kvs.append(_gguf_kv("tokenizer.ggml.model", _GGUF_TYPE_STRING, _gguf_str("gpt2" if hasattr(tok, "tk") else "llama")))
            kvs.append(_gguf_kv("tokenizer.ggml.tokens", _GGUF_TYPE_ARRAY, arr_payload))
            kvs.append(_gguf_kv("tokenizer.ggml.eos_token_id", _GGUF_TYPE_UINT32, struct.pack("<I", int(getattr(tok, "eos_id", 2)))))

    tensor_infos: list[bytes] = []
    tensor_blobs: list[bytes] = []
    offset = 0
    for hf_name, arr in hf_weights.items():
        gname = _gguf_tensor_name(hf_name)
        a = np.ascontiguousarray(arr, dtype=np.float32)
        # Keep 1-D norm weights in F32 for numerical accuracy (llama.cpp convention)
        if a.ndim == 1 or quant == "f32":
            ttype = _GGML_TYPE_F32
            blob = a.tobytes()
        elif quant == "q4_0" and a.shape[-1] % 32 == 0:
            ttype = _GGML_TYPE_Q4_0
            blob = _quantize_q4_0(a)
        elif quant == "q8_0" and a.shape[-1] % 32 == 0:
            ttype = _GGML_TYPE_Q8_0
            blob = _quantize_q8_0(a)
        else:
            ttype = _GGML_TYPE_F16
            blob = a.astype(np.float16).tobytes()
        # GGUF stores dimensions reversed (ne[0] = innermost/fastest-varying axis)
        dims = list(reversed(a.shape))
        tinfo = _gguf_str(gname) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        tinfo += struct.pack("<IQ", ttype, offset)
        tensor_infos.append(tinfo)
        pad_len = (-len(blob)) % _GGUF_ALIGN
        tensor_blobs.append(blob + (b"\x00" * pad_len))
        offset += len(blob) + pad_len

    header = bytearray()
    header += struct.pack("<IIQQ", _GGUF_MAGIC, _GGUF_VERSION, len(tensor_infos), len(kvs))
    for kv in kvs:
        header += kv
    for ti in tensor_infos:
        header += ti
    hpad = (-len(header)) % _GGUF_ALIGN
    header += b"\x00" * hpad

    with open(out_path, "wb") as f:
        f.write(header)
        for blob in tensor_blobs:
            f.write(blob)
    return out_path


# ---------------------------------------------------------------- Hugging Face export for Ned Kelly hybrid hulls


def _export_spm_tokenizer_hf(tok, out_dir: Path) -> dict[str, int]:
    """Export Thorp's SentencePiece or Byte-BPE (`dolma2`) tokeniser into standard HF files."""
    if not hasattr(tok, "sp"):
        # Support BPETokeniser / dolma2 tokenizers that expose `tokenizer.json` instead of SentencePiece `tok.sp`.
        tok_dir = Path(tok.dir) if hasattr(tok, "dir") and tok.dir is not None else None
        existing_tj = tok_dir / "tokenizer.json" if tok_dir is not None else None
        if existing_tj is None or not existing_tj.is_file():
            raise ValueError(
                "HF tokenizer export requires either SentencePiece `tok.sp` or a `tokenizer.json` file in `tok.dir`"
            )
        raw_tj = existing_tj.read_text(encoding="utf-8")
        (out_dir / "tokenizer.json").write_text(raw_tj, encoding="utf-8")
        tj = json.loads(raw_tj)
        special_ids: dict[str, int] = {}
        for item in tj.get("added_tokens") or []:
            if isinstance(item, dict) and isinstance(item.get("content"), str) and "id" in item:
                if item.get("special") or (item["content"].startswith("<") and item["content"].endswith(">")):
                    special_ids[item["content"]] = int(item["id"])
        bos_tok = "<bos>" if "<bos>" in special_ids else "<s>"
        eos_tok = "<end>" if "<end>" in special_ids else ("<eos>" if "<eos>" in special_ids else "</s>")
        unk_tok = "<unk>" if "<unk>" in special_ids else eos_tok
        pad_tok = "<pad>" if "<pad>" in special_ids else unk_tok
        (out_dir / "special_tokens_map.json").write_text(
            json.dumps(
                {
                    "bos_token": bos_tok,
                    "eos_token": eos_tok,
                    "unk_token": unk_tok,
                    "pad_token": pad_tok,
                    "additional_special_tokens": [
                        t for t in special_ids if t not in (bos_tok, eos_tok, unk_tok, pad_tok)
                    ],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (out_dir / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "PreTrainedTokenizerFast",
                    "bos_token": bos_tok,
                    "eos_token": eos_tok,
                    "unk_token": unk_tok,
                    "pad_token": pad_tok,
                    "model_max_length": 4096,
                    "clean_up_tokenization_spaces": False,
                    "chat_template": NOTHINGUP_CHAT_TEMPLATE,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return special_ids

    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers

    sp = tok.sp
    vocab_size = int(sp.get_piece_size())
    vocab: dict[str, int] = {}
    added_tokens: list[dict] = []
    special_ids: dict[str, int] = {}

    for i in range(vocab_size):
        piece = sp.id_to_piece(i)
        vocab[piece] = i
        if sp.is_control(i) or (piece.startswith("<") and piece.endswith(">") and len(piece) > 2):
            special_ids[piece] = i
            added_tokens.append(
                {
                    "id": i,
                    "content": piece,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                }
            )

    # Copy raw spm.model if available
    if hasattr(tok, "dir"):
        spm_src = Path(tok.dir) / "spm.model"
        if spm_src.is_file():
            (out_dir / "tokenizer.model").write_bytes(spm_src.read_bytes())

    # Build a ByteFallback-compatible Metaspace BPE tokenizers.Tokenizer from the SPM model
    # (or reuse an existing tokenizer.json if the tokeniser dir already holds one).
    existing_tj = Path(tok.dir) / "tokenizer.json" if hasattr(tok, "dir") else None
    if existing_tj is not None and existing_tj.is_file():
        (out_dir / "tokenizer.json").write_bytes(existing_tj.read_bytes())
    else:
        # Extract BPE merges from SPM pieces in score order (SentencePiece BPE stores negative rank scores)
        piece_set = set(vocab.keys())
        merges: list[tuple[str, str]] = []
        scored: list[tuple[float, str]] = []
        for i in range(vocab_size):
            if sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i):
                continue
            p = sp.id_to_piece(i)
            if len(p) > 1 and not (p.startswith("<") and p.endswith(">")):
                scored.append((float(sp.get_score(i)), p))
        scored.sort(key=lambda t: -t[0])
        for _, p in scored:
            for split_idx in range(1, len(p)):
                left, right = p[:split_idx], p[split_idx:]
                if left in piece_set and right in piece_set:
                    merges.append((left, right))
                    break
        bpe = models.BPE(vocab=vocab, merges=merges, unk_token="<unk>", byte_fallback=True)
        hf_tok = Tokenizer(bpe)
        hf_tok.normalizer = normalizers.Sequence([normalizers.NFC()])  # type: ignore[assignment]
        hf_tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")  # type: ignore[assignment]
        hf_tok.decoder = decoders.Sequence(  # type: ignore[assignment]
            [
                decoders.Replace("▁", " "),
                decoders.ByteFallback(),
                decoders.Fuse(),
                decoders.Strip(content=" ", left=1, right=0),
            ]
        )
        tj = json.loads(hf_tok.to_str())
        tj["added_tokens"] = added_tokens
        (out_dir / "tokenizer.json").write_text(json.dumps(tj, indent=2, ensure_ascii=False), encoding="utf-8")

    bos_tok = "<bos>" if "<bos>" in special_ids else "<s>"
    eos_tok = "<end>" if "<end>" in special_ids else ("<eos>" if "<eos>" in special_ids else "</s>")
    unk_tok = "<unk>"
    pad_tok = "<pad>" if "<pad>" in special_ids else unk_tok

    (out_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "bos_token": bos_tok,
                "eos_token": eos_tok,
                "unk_token": unk_tok,
                "pad_token": pad_tok,
                "additional_special_tokens": [
                    t for t in special_ids if t not in (bos_tok, eos_tok, unk_tok, pad_tok)
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": bos_tok,
                "eos_token": eos_tok,
                "unk_token": unk_tok,
                "pad_token": pad_tok,
                "model_max_length": 4096,
                "clean_up_tokenization_spaces": False,
                "chat_template": NOTHINGUP_CHAT_TEMPLATE,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return special_ids


def render_ned_kelly_model_card(
    cfg: dict,
    *,
    model_name: str = "Ned Kelly 7M",
    repo_id: str = "NothingUp/Ned-Kelly-7M",
    run_name: str = "",
    run_id: str = "",
    params: int = 0,
    passport: dict | None = None,
) -> str:
    """Render a Hugging Face Model Card (`README.md`) linking to nothingup.org/library and wings."""
    corpus_ver = ((passport or {}).get("corpus") or {}).get("version") or "au-v10"
    corpus_digest = (((passport or {}).get("corpus") or {}).get("digest") or "")[:12]
    tokens_seen = ((passport or {}).get("training") or {}).get("tokens_cumulative") or (
        ((passport or {}).get("training") or {}).get("tokens_seen")
    )
    tok_str = f"{tokens_seen / 1e9:.2f}B" if isinstance(tokens_seen, (int, float)) and tokens_seen > 0 else "7.13B"
    param_str = f"{params:,}" if params else "6,972,896"
    corpus_line = f"`{corpus_ver}` (`{corpus_digest}`)" if corpus_digest else f"`{corpus_ver}`"

    return f"""---
license: cc-by-nc-4.0
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- ned-kelly
- nothing-up
- tool-calling
- mamba-2
- hybrid
- australian
- small-language-model
- browser-llm
---

# {model_name}

**{model_name}** is an open, fully receipted **{param_str}-parameter** hybrid parallel Attention + Mamba-2 language model built by **[Nothing Up](https://nothingup.org)** — an Australian non-profit AI lab where every training input, setting, and evaluation reading can be checked end to end.

Ned Kelly 7M is built primarily as a **tiny browser-scale tool caller** (Nothing Up Tool Ontology v2, including `browser.renvois` + Wikipedia grounding, `browser.lookup`, `browser.js`, and Australian classification ratings) with an unmistakably Australian voice.

## Links

- **Live site & browser console:** https://nothingup.org
- **Try Ned Kelly in your browser tab:** https://nothingup.org/ned-kelly
- **Full Corpus & Library:** https://nothingup.org/library
- **Library Wings (5 categories × 5 rooms):** https://nothingup.org/library/wings
- **Leaderboard & Record Book:** https://nothingup.org/leaderboard
- **The Charter (5 Articles):** https://nothingup.org/purpose
- **Licensing:** https://nothingup.org/licensing
- **The Book (*Nothing Up*):** https://nothingup.org/book
- **Open-source training harness (GitHub):** https://github.com/Nothing-up/engine

## Architecture & Provenance

| Field | Value |
|---|---|
| Parameters | **{param_str}** |
| Architecture | Parallel Attention ({cfg['num_attention_heads']} heads, head_dim {cfg['head_dim']}, QK-norm, RoPE) + Mamba-2 SSM (`d_inner={cfg['mamba_d_inner']}`, {cfg['mamba_heads']} heads, `d_state={cfg['mamba_d_state']}`, `d_conv={cfg['mamba_d_conv']}`) |
| Depth × Width | {cfg['num_hidden_layers']} layers × {cfg['hidden_size']} width, SwiGLU (`intermediate_size={cfg['intermediate_size']}`), RMSNorm, tied embeddings |
| Context window | {cfg['max_position_embeddings']:,} tokens |
| Tokeniser | {cfg['vocab_size']:,}-piece SentencePiece BPE (`byte_fallback=true`, 19 control tokens) |
| Tokens read | {tok_str} |
| Corpus manifest | {corpus_line} — inspect every title, source, rights line, and SHA-256 at https://nothingup.org/library and https://nothingup.org/library/wings |
| Run | `{run_name or '7m@c9'}`{f' (`{run_id[:12]}`)' if run_id else ''} |
| Passport | Included in this repository as [`passport.json`](passport.json) (when docked) |

## Quickstart (`transformers`)

Because Ned Kelly uses a custom parallel Attention + Mamba-2 block, pass `trust_remote_code=True` (the self-contained `configuration_ned_kelly.py` and `modeling_ned_kelly.py` files are included in this repo):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{repo_id}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, torch_dtype=torch.bfloat16)
model.eval()

prompt = "<question>What happened in Australian news in the last 4 hours?<answer>"
inputs = tok(prompt, return_tensors="pt")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=False))
```

## What It Does — and What It Does Not

- **Built for:** Fast, local/browser tool calling across Nothing Up’s Tool Ontology v2 (`browser.js`, `browser.renvois`, `browser.lookup`, `browser.read_page`, `internet.news`), delegating calculation and encyclopaedic lookup to tools rather than memorising facts in 7M weights, plus Australian classification rating & declining.
- **Not built for:** General encyclopaedic trivia from memory (at 7M parameters, zero-shot ARC is near chance), long-form creative writing, or native internal chain-of-thought reasoning (see **Ned Kelly 100M** on [nothingup.org/leaderboard](https://nothingup.org/leaderboard)).

## Licensing

- **Model weights & corpus:** [CC BY-NC 4.0](LICENSE) — train, run, and share freely for any non-commercial purpose with attribution. Commercial release requires prior written approval from Nothing Up. See [NOTICE.md](NOTICE.md) and https://nothingup.org/licensing.
- **Code & modeling files (`configuration_ned_kelly.py`, `modeling_ned_kelly.py`):** Apache-2.0.
"""


def export_hf_ned_kelly(
    spec: dict,
    weights: dict[str, np.ndarray],
    out_dir: Path,
    *,
    tok=None,
    dtype: str = "bfloat16",
    passport: dict | None = None,
    model_name: str = "Ned Kelly 7M",
    repo_id: str = "NothingUp/Ned-Kelly-7M",
    run_name: str = "",
    run_id: str = "",
) -> Path:
    """Export a Ned Kelly hybrid parallel Attention + Mamba-2 checkpoint to Hugging Face Transformers.

    Writes `config.json` (with `auto_map`), standalone `configuration_ned_kelly.py` and `modeling_ned_kelly.py`,
    `model.safetensors`, `generation_config.json`, `chat_template.jinja`, tokenizer files, `LICENSE`, `NOTICE.md`,
    optional `passport.json`, and `README.md`.
    """
    from safetensors.torch import save_file

    m = spec.get("model") or {}
    _refuse_experts(spec, weights, "Ned Kelly HF export")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = _resolved_cfg(spec, weights)
    e = components.ext_switches(m)
    mixer = str(e.get("mixer") or m.get("mixer") or "parallel")
    if mixer not in ("parallel", "attention", "mamba2"):
        raise ValueError(f"Ned Kelly HF export supports parallel/attention/mamba2 mixers, got {mixer!r}")

    # Derive Mamba-2 dimensions directly from weights when present
    mamba_cfg = e.get("mamba") or {}
    mamba_d_inner = int(weights["layers.0.ssm.norm.weight"].shape[0]) if "layers.0.ssm.norm.weight" in weights else int(mamba_cfg.get("expand", 2)) * info["width"]
    mamba_heads = int(weights["layers.0.ssm.A_log"].shape[0]) if "layers.0.ssm.A_log" in weights else int(mamba_cfg.get("heads") or max(1, mamba_d_inner // 32))
    mamba_head_dim = mamba_d_inner // mamba_heads
    if "layers.0.ssm.conv_w" in weights:
        conv_dim = int(weights["layers.0.ssm.conv_w"].shape[0])
        mamba_d_conv = int(weights["layers.0.ssm.conv_w"].shape[1])
        mamba_d_state = (conv_dim - mamba_d_inner) // 2
    else:
        mamba_d_conv = int(mamba_cfg.get("d_conv", 4))
        mamba_d_state = int(mamba_cfg.get("d_state", 16))

    t_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    tensors = {k: torch.from_numpy(np.asarray(v)).to(t_dtype) for k, v in weights.items()}
    save_file(tensors, str(out_dir / "model.safetensors"))

    special_ids: dict[str, int] = {}
    if tok is not None:
        special_ids = _export_spm_tokenizer_hf(tok, out_dir)

    bos_id = int(special_ids.get("<bos>", getattr(tok, "bos_id", 1) if tok is not None else 4))
    eos_ids = sorted(
        {
            i
            for i in (
                special_ids.get("<end>"),
                special_ids.get("<eos>"),
                int(getattr(tok, "eos_id", 2)) if tok is not None else 2,
            )
            if isinstance(i, int) and i >= 0
        }
    )
    primary_eos = special_ids.get("<end>", eos_ids[0] if eos_ids else 2)

    cfg = {
        "architectures": ["NedKellyForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_ned_kelly.NedKellyConfig",
            "AutoModelForCausalLM": "modeling_ned_kelly.NedKellyForCausalLM",
        },
        "model_type": "ned_kelly",
        "vocab_size": info["vocab"],
        "hidden_size": info["width"],
        "intermediate_size": info["intermediate"],
        "num_hidden_layers": info["layers"],
        "num_attention_heads": info["heads"],
        "num_key_value_heads": info["kv_heads"],
        "head_dim": info["head_dim"],
        "max_position_embeddings": info["context"],
        "rms_norm_eps": 1e-5,
        "rope_theta": info["rope_base"],
        "qk_norm": info["qk_norm"],
        "tie_word_embeddings": not info["untied"],
        "mixer": mixer,
        "feed_forward": info["ffn"],
        "mamba_expand": max(1, mamba_d_inner // info["width"]),
        "mamba_d_inner": mamba_d_inner,
        "mamba_heads": mamba_heads,
        "mamba_head_dim": mamba_head_dim,
        "mamba_d_state": mamba_d_state,
        "mamba_d_conv": mamba_d_conv,
        "mamba_chunk_size": int(mamba_cfg.get("chunk", 64)),
        "bos_token_id": bos_id,
        "eos_token_id": eos_ids if len(eos_ids) > 1 else primary_eos,
        "pad_token_id": 0,
        "torch_dtype": dtype,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": bos_id,
                "eos_token_id": eos_ids if len(eos_ids) > 1 else primary_eos,
                "pad_token_id": 0,
                "do_sample": False,
                "max_new_tokens": 256,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "chat_template.jinja").write_text(NOTHINGUP_CHAT_TEMPLATE, encoding="utf-8")

    # Copy standalone configuration_ned_kelly.py and modeling_ned_kelly.py
    pkg_dir = Path(__file__).resolve().parent / "hf_ned_kelly"
    for fname in ("configuration_ned_kelly.py", "modeling_ned_kelly.py"):
        (out_dir / fname).write_text((pkg_dir / fname).read_text(encoding="utf-8"), encoding="utf-8")

    # Copy licence & notice from repository root if present
    repo_root = Path(__file__).resolve().parents[3]
    for src_name, dst_name in (("LICENSE-DATA", "LICENSE"), ("NOTICE.md", "NOTICE.md")):
        src = repo_root / src_name
        if src.is_file():
            (out_dir / dst_name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    if passport is not None:
        (out_dir / "passport.json").write_text(json.dumps(passport, indent=2) + "\n", encoding="utf-8")

    total_params = sum(int(np.asarray(v).size) for v in weights.values())
    readme = render_ned_kelly_model_card(
        cfg,
        model_name=model_name,
        repo_id=repo_id,
        run_name=run_name or str(spec.get("name") or ""),
        run_id=run_id,
        params=total_params,
        passport=passport,
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return out_dir


# ------------------------------------------------------------------ Option C (4:1 GDN + NoPE) HF & Q4 WebGPU Export

NOTHINGUP_AGENT_CHAT_TEMPLATE = (
    "{% if tools %}<tools>{{ tools | tojson }}</tools>\n{% endif %}"
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}<system>{{ m['content'] }}</system>\n"
    "{% elif m['role'] == 'user' %}<question>{{ m['content'] }}"
    "{% elif m['role'] == 'tool' %}<tool_response>{{ m['content'] }}</tool_response>"
    "{% elif m['role'] == 'assistant' %}"
    "{% if m.get('reasoning_content') %}<think>{{ m['reasoning_content'] }}</think>{% endif %}"
    "{% if m.get('tool_calls') %}{% for tc in m['tool_calls'] %}"
    "<tool_call>{{ {'name': tc['function']['name'], 'arguments': tc['function']['arguments']} | tojson }}</tool_call>"
    "{% endfor %}{% endif %}"
    "{% if m.get('content') %}<answer>{{ m['content'] }}<end>{% endif %}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{% if enable_thinking %}<think>{% else %}<answer>{% endif %}{% endif %}"
)


def _infer_gdn_architecture(spec: dict, weights: dict[str, np.ndarray]) -> dict:
    """Derive exact Option C (4:1 GDN + NoPE + ValRes + Softplus Gate) geometry from spec & weight shapes."""
    m = spec.get("model") or {}
    e = components.ext_switches(m)
    info = _resolved_cfg(spec, weights)
    n_layers = info["layers"]
    layer_types: list[str] = []
    for i in range(n_layers):
        if f"layers.{i}.delta.qkv.weight" in weights:
            layer_types.append("linear_attention")
        elif f"layers.{i}.attn.q_proj.weight" in weights or f"layers.{i}.attn.qkv.weight" in weights:
            layer_types.append("full_attention")
        else:
            raise ValueError(f"Unsupported layer {i} in NothingUpGDN export (expected deltanet or attention)")

    dn_cfg = e.get("deltanet") or {}
    first_dn = next((i for i, t in enumerate(layer_types) if t == "linear_attention"), None)
    if first_dn is not None:
        dn_heads = int(weights[f"layers.{first_dn}.delta.A_log"].shape[0])
        dn_head_dim = int(weights[f"layers.{first_dn}.delta.norm.weight"].shape[0])
        dn_conv = int(weights[f"layers.{first_dn}.delta.conv_w"].shape[1])
    else:
        dn_heads = int(dn_cfg.get("heads") or info["heads"])
        dn_head_dim = int(dn_cfg.get("head_dim") or info["head_dim"])
        dn_conv = int(dn_cfg.get("d_conv", 4))

    allow_neg_eigval = bool(dn_cfg.get("allow_neg_eigval", False))
    if not allow_neg_eigval and isinstance(m.get("layout"), list):
        allow_neg_eigval = any(
            bool((entry.get("deltanet") or {}).get("allow_neg_eigval", False))
            for entry in m["layout"]
            if isinstance(entry, dict)
        )

    first_attn = next((i for i, t in enumerate(layer_types) if t == "full_attention"), None)
    if first_attn is not None:
        has_qk_norm = f"layers.{first_attn}.attn.q_norm.weight" in weights
        has_val_res = any(f"layers.{i}.attn.vmix" in weights for i in range(n_layers))
        if f"layers.{first_attn}.attn.q_proj.weight" in weights:
            q_out = int(weights[f"layers.{first_attn}.attn.q_proj.weight"].shape[0])
            k_out = int(weights[f"layers.{first_attn}.attn.k_proj.weight"].shape[0])
            hd = int(weights[f"layers.{first_attn}.attn.q_norm.weight"].shape[0]) if has_qk_norm else info["head_dim"]
            attn_heads = q_out // hd
            attn_kv_heads = k_out // hd
        else:
            qkv_out = int(weights[f"layers.{first_attn}.attn.qkv.weight"].shape[0])
            hd = int(weights[f"layers.{first_attn}.attn.q_norm.weight"].shape[0]) if has_qk_norm else info["head_dim"]
            attn_heads = (qkv_out // 3) // hd
            attn_kv_heads = attn_heads
        has_gate_proj = f"layers.{first_attn}.attn.gate_proj.weight" in weights
        attn_gate = str(e.get("attn_gate") or m.get("attn_gate") or ("softplus" if has_gate_proj else "")) or None
    else:
        has_qk_norm = info["qk_norm"]
        has_val_res = bool(m.get("value_residual", False))
        attn_heads = info["heads"]
        attn_kv_heads = info["kv_heads"]
        hd = info["head_dim"]
        attn_gate = str(e.get("attn_gate") or m.get("attn_gate") or "") or None

    positions = str(e.get("positions") or m.get("positions") or "nope")
    if isinstance(m.get("layout"), list) and first_attn is not None and first_attn < len(m["layout"]):
        entry_pos = m["layout"][first_attn].get("positions")
        if entry_pos:
            positions = str(entry_pos)

    return {
        **info,
        "layer_types": layer_types,
        "heads": attn_heads,
        "kv_heads": attn_kv_heads,
        "head_dim": hd,
        "qk_norm": has_qk_norm,
        "value_residual": has_val_res,
        "attn_gate": attn_gate,
        "positions": positions,
        "deltanet_heads": dn_heads,
        "deltanet_head_dim": dn_head_dim,
        "deltanet_conv": dn_conv,
        "allow_neg_eigval": allow_neg_eigval,
    }


def export_hf_nothingup_gdn(
    spec: dict,
    weights: dict[str, np.ndarray],
    out_dir: Path,
    *,
    tok=None,
    dtype: str = "bfloat16",
    model_name: str = "Nothing Up 100M (Option C)",
    repo_id: str = "NothingUp/NothingUp-100M",
    licence: str = "apache-2.0",
) -> Path:
    """Export an Option C hybrid 4:1 Gated DeltaNet + Global NoPE checkpoint to Hugging Face Transformers.

    Writes `config.json` (with `auto_map`), standalone `configuration_nothingup_gdn.py` and
    `modeling_nothingup_gdn.py`, `model.safetensors`, `generation_config.json`, `chat_template.jinja`,
    optional tokenizer files, and `README.md`. Drops MTP auxiliary heads (`mtp.*` and `mtp_heads.*`) cleanly
    for inference.
    """
    from safetensors.torch import save_file

    m = spec.get("model") or {}
    if m.get("feed_forward") == "moe" or any(".mlp.router." in k or ".mlp.experts." in k for k in weights):
        raise ValueError("NothingUpGDN HF export does not support MoE routers")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Exclude training-only MTP auxiliary heads from inference export
    infer_weights = {k: v for k, v in weights.items() if not k.startswith(("mtp.", "mtp_heads."))}
    info = _infer_gdn_architecture(spec, infer_weights)

    t_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    tensors = {}
    for k, v in infer_weights.items():
        arr = np.asarray(v)
        # Keep 1D DeltaNet dynamics / vmix parameters in float32 for numerical stability
        keep_f32 = k.endswith((".A_log", ".dt_bias", ".vmix"))
        tensors[k] = torch.from_numpy(arr).to(torch.float32 if keep_f32 else t_dtype)
    save_file(tensors, str(out_dir / "model.safetensors"))

    special_ids: dict[str, int] = {}
    if tok is not None:
        special_ids = _export_spm_tokenizer_hf(tok, out_dir)

    bos_id = int(special_ids.get("<bos>", getattr(tok, "bos_id", 1) if tok is not None else 1))
    eos_ids = sorted(
        {
            i
            for i in (
                special_ids.get("<end>"),
                special_ids.get("<eos>"),
                int(getattr(tok, "eos_id", 2)) if tok is not None else 2,
            )
            if isinstance(i, int) and i >= 0
        }
    )
    primary_eos = special_ids.get("<end>", eos_ids[0] if eos_ids else 2)

    cfg = {
        "architectures": ["NothingUpGDNForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_nothingup_gdn.NothingUpGDNConfig",
            "AutoModelForCausalLM": "modeling_nothingup_gdn.NothingUpGDNForCausalLM",
        },
        "model_type": "nothingup_gdn",
        "vocab_size": info["vocab"],
        "hidden_size": info["width"],
        "intermediate_size": info["intermediate"],
        "num_hidden_layers": info["layers"],
        "layer_types": info["layer_types"],
        "num_attention_heads": info["heads"],
        "num_key_value_heads": info["kv_heads"],
        "head_dim": info["head_dim"],
        "max_position_embeddings": info["context"],
        "rms_norm_eps": 1e-5,
        "positions": info["positions"],
        "rope_theta": info["rope_base"],
        "qk_norm": info["qk_norm"],
        "value_residual": info["value_residual"],
        "attn_gate": info["attn_gate"],
        "feed_forward": info["ffn"],
        "tie_word_embeddings": not info["untied"],
        "deltanet_heads": info["deltanet_heads"],
        "deltanet_head_dim": info["deltanet_head_dim"],
        "deltanet_conv": info["deltanet_conv"],
        "allow_neg_eigval": info["allow_neg_eigval"],
        "use_cache": True,
        "bos_token_id": bos_id,
        "eos_token_id": eos_ids if len(eos_ids) > 1 else primary_eos,
        "pad_token_id": 0,
        "torch_dtype": dtype,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": bos_id,
                "eos_token_id": eos_ids if len(eos_ids) > 1 else primary_eos,
                "pad_token_id": 0,
                "do_sample": False,
                "max_new_tokens": 256,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "chat_template.jinja").write_text(NOTHINGUP_AGENT_CHAT_TEMPLATE, encoding="utf-8")

    pkg_dir = Path(__file__).resolve().parent / "hf_nothingup_gdn"
    for fname in ("configuration_nothingup_gdn.py", "modeling_nothingup_gdn.py"):
        (out_dir / fname).write_text((pkg_dir / fname).read_text(encoding="utf-8"), encoding="utf-8")

    total_params = sum(int(np.asarray(v).size) for v in infer_weights.values())
    n_dn = sum(1 for t in info["layer_types"] if t == "linear_attention")
    n_at = sum(1 for t in info["layer_types"] if t == "full_attention")
    readme = (
        f"---\nlicense: {licence}\nlanguage:\n- en\npipeline_tag: text-generation\ntags:\n"
        f"- nothingup\n- gated-deltanet\n- tool-calling\n- micro-reasoning\n- webgpu\n---\n\n"
        f"# {model_name}\n\n"
        f"- **Parameters:** {total_params:,}\n"
        f"- **Backbone:** {n_dn}× Gated DeltaNet (`allow_neg_eigval={info['allow_neg_eigval']}`) + "
        f"{n_at}× Global {info['positions'].upper()} GQA (`{info['heads']}Q/{info['kv_heads']}KV`, `hd={info['head_dim']}`)\n"
        f"- **Features:** SwiGLU (`{info['intermediate']}`), QK-Norm={info['qk_norm']}, "
        f"Value Residual={info['value_residual']}, Attention Gate={info['attn_gate']}\n"
        f"- **Quickstart:** `AutoModelForCausalLM.from_pretrained({repo_id!r}, trust_remote_code=True)`\n"
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return out_dir


def pack_q4_0(
    weight: np.ndarray,
    *,
    group_size: int = 32,
    scale_dtype: str = "f32",
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a 2D float weight `(N, K)` into symmetric group-wise Q4_0 (`uint32` packed nibbles + `f32`/`f16` scales).

    Each group of `group_size` (default 32, must be divisible by 8) weights shares one scale
    `s = max(|w|) / 7.0` stored as `float32` (`scale_dtype="f32"`, 4 bytes/group) or IEEE-754 `float16`
    (`scale_dtype="f16"`, 2 bytes/group). Signed 4-bit integers `q in [-8, 7]` are stored biased by +8 as
    unsigned nibbles `u in [0, 15]`, 8 consecutive nibbles per little-endian `uint32` word.

    Quantisation always uses the `float32` scale for computing nibbles so `packed` is identical between
    `scale_dtype="f32"` and `scale_dtype="f16"`, avoiding integer-rounding jumps when comparing the two.
    """
    if scale_dtype not in ("f32", "f16"):
        raise ValueError(f"scale_dtype must be 'f32' or 'f16', got {scale_dtype!r}")
    arr = np.asarray(weight, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"pack_q4_0 expects 2D weight, got shape {arr.shape}")
    N, K = arr.shape
    if group_size <= 0 or group_size % 8 != 0 or K % group_size != 0:
        raise ValueError(f"K={K} must be divisible by group_size={group_size} (positive multiple of 8)")
    G = K // group_size
    blocks = arr.reshape(N, G, group_size)
    max_abs = np.max(np.abs(blocks), axis=-1)  # (N, G)
    scales_f32 = (max_abs / 7.0).astype(np.float32)
    inv_scales = np.zeros_like(scales_f32)
    np.divide(1.0, scales_f32, out=inv_scales, where=scales_f32 > 0.0)
    inv_scales = inv_scales[..., None]
    q = np.clip(np.rint(blocks * inv_scales), -8, 7).astype(np.int32)
    u = (q + 8).astype(np.uint32)  # [0, 15]
    u8 = u.reshape(N, K // 8, 8)
    packed = np.zeros((N, K // 8), dtype=np.uint32)
    for j in range(8):
        packed |= u8[:, :, j] << np.uint32(4 * j)
    scales = scales_f32.astype(np.float16) if scale_dtype == "f16" else scales_f32
    return packed, scales


def unpack_q4_0(packed: np.ndarray, scales: np.ndarray, *, group_size: int = 32) -> np.ndarray:
    """Exact float32 dequantisation reference matching the WGSL `matmul_q4` / `logits_q4` shaders.

    Accepts either `float32` or `float16` scale arrays (converting `f16` scales cleanly to `float32`,
    matching WGSL `unpack2x16float`).
    """
    p = np.asarray(packed, dtype=np.uint32)
    s = np.asarray(scales, dtype=np.float32)
    N, words = p.shape
    K = words * 8
    u8 = np.empty((N, words, 8), dtype=np.int32)
    for j in range(8):
        u8[:, :, j] = ((p >> np.uint32(4 * j)) & np.uint32(0xF)).astype(np.int32) - 8
    blocks = u8.reshape(N, K // group_size, group_size).astype(np.float32)
    return (blocks * s[..., None]).reshape(N, K)


def _resolve_group_size(name: str, default_group_size: int, overrides: dict[str, int] | None) -> int:
    """Resolve per-tensor `group_size` via exact match, longest prefix match, then regex search."""
    if not overrides:
        return int(default_group_size)
    if name in overrides:
        return int(overrides[name])
    best_prefix_len = -1
    best_prefix_gs: int | None = None
    for pat, gs in overrides.items():
        if name.startswith(pat) and len(pat) > best_prefix_len:
            best_prefix_len = len(pat)
            best_prefix_gs = int(gs)
    if best_prefix_gs is not None:
        return best_prefix_gs
    for pat, gs in overrides.items():
        if re.search(pat, name):
            return int(gs)
    return int(default_group_size)


def qat_group_size(spec: dict, asked: int | None = None) -> int:
    """The groups the 4-bit file is rounded in: those the spec's QAT trained with. Asking for others is refused;
    a spec with no QAT takes what is asked, else 32."""
    blocks = [spec.get("optim") or {}, *(spec.get("phases") or [])]
    cfgs = [b["qat"] for b in blocks if isinstance(b, dict) and isinstance(b.get("qat"), dict)]
    if not cfgs:
        return int(asked or 32)
    cfg = cfgs[-1]
    bits, size = int(cfg.get("bits", 4)), int(cfg.get("group_size", 64))
    if bits != 4 or cfg.get("scheme"):
        raise ValueError(f"this export writes int4 groups; the spec's QAT is {cfg}")
    if asked is not None and int(asked) != size:
        raise ValueError(f"the spec trained with QAT groups of {size}; an export in groups of {asked} would not match")
    return size


def export_webgpu_q4(
    spec: dict,
    weights: dict[str, np.ndarray],
    out_dir: Path,
    *,
    group_size: int | None = None,
    scale_dtype: str = "f32",
    group_size_overrides: dict[str, int] | None = None,
    keep_embeddings_fp16: bool = False,
) -> Path:
    """Export an Option C (4:1 GDN + NoPE) checkpoint as a compact Q4_0 browser WebGPU bundle.

    Writes `manifest.json` + 16-byte-aligned `weights.bin`. Respects QAT `group_size` (via
    `qat_group_size`). Keeps `tok.weight` in `q4_0` by default for compatibility with the
    `nothingup-gdn-q4-v1` browser WebGPU runtime; pass `keep_embeddings_fp16=True` to opt in
    to IEEE-754 `f16` embeddings for runtimes supporting `f16` embedding tables.
    """
    if scale_dtype not in ("f32", "f16"):
        raise ValueError(f"scale_dtype must be 'f32' or 'f16', got {scale_dtype!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    infer_weights = {k: v for k, v in weights.items() if not k.startswith(("mtp.", "mtp_heads."))}
    _refuse_experts(spec, infer_weights, "export_webgpu_q4")
    info = _infer_gdn_architecture(spec, infer_weights)

    resolved_gs = qat_group_size(spec, group_size)
    blocks = [spec.get("optim") or {}, *(spec.get("phases") or [])]
    qat_cfgs = [b["qat"] for b in blocks if isinstance(b, dict) and isinstance(b.get("qat"), dict)]
    qat_embeddings = bool(qat_cfgs[-1].get("embeddings", False)) if qat_cfgs else None

    buf = bytearray()
    entries: dict[str, dict] = {}
    scale_np_dtype = "<f2" if scale_dtype == "f16" else "<f4"

    def _align16() -> int:
        rem = len(buf) % 16
        if rem:
            buf.extend(b"\x00" * (16 - rem))
        return len(buf)

    for name in sorted(infer_weights.keys()):
        arr = np.asarray(infer_weights[name], dtype=np.float32)
        tensor_gs = _resolve_group_size(name, resolved_gs, group_size_overrides)
        if tensor_gs <= 0 or tensor_gs % 8 != 0:
            raise ValueError(f"Invalid group_size={tensor_gs} for tensor {name!r} (must be positive multiple of 8)")
        if keep_embeddings_fp16 and name in ("tok.weight", "head.weight"):
            data_off = _align16()
            f16_bytes = np.ascontiguousarray(arr, dtype="<f2").tobytes()
            buf.extend(f16_bytes)
            entries[name] = {
                "dtype": "f16",
                "shape": list(arr.shape),
                "offset": data_off,
                "bytes": len(f16_bytes),
            }
            continue
        if arr.ndim == 2 and arr.shape[1] >= tensor_gs and arr.shape[1] % tensor_gs == 0:
            packed, scales = pack_q4_0(arr, group_size=tensor_gs, scale_dtype=scale_dtype)
            data_off = _align16()
            p_bytes = np.ascontiguousarray(packed, dtype="<u4").tobytes()
            buf.extend(p_bytes)
            scales_off = _align16()
            s_bytes = np.ascontiguousarray(scales, dtype=scale_np_dtype).tobytes()
            buf.extend(s_bytes)
            entries[name] = {
                "dtype": "q4_0",
                "shape": list(arr.shape),
                "group_size": tensor_gs,
                "scales_dtype": scale_dtype,
                "offset": data_off,
                "bytes": len(p_bytes),
                "scales_offset": scales_off,
                "scales_bytes": len(s_bytes),
            }
        else:
            data_off = _align16()
            f_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            buf.extend(f_bytes)
            entries[name] = {
                "dtype": "f32",
                "shape": list(arr.shape),
                "offset": data_off,
                "bytes": len(f_bytes),
            }

    weights_path = out_dir / "weights.bin"
    weights_path.write_bytes(bytes(buf))

    manifest = {
        "format": "nothingup-gdn-q4-v1",
        "group_size": resolved_gs,
        "scales_dtype": scale_dtype,
        "qat_embeddings": qat_embeddings,
        "total_bytes": len(buf),
        "model": {
            "vocab_size": info["vocab"],
            "hidden_size": info["width"],
            "intermediate_size": info["intermediate"],
            "num_hidden_layers": info["layers"],
            "layer_types": info["layer_types"],
            "num_attention_heads": info["heads"],
            "num_key_value_heads": info["kv_heads"],
            "head_dim": info["head_dim"],
            "max_position_embeddings": info["context"],
            "rms_norm_eps": 1e-5,
            "positions": info["positions"],
            "rope_theta": info["rope_base"],
            "qk_norm": info["qk_norm"],
            "value_residual": info["value_residual"],
            "attn_gate": info["attn_gate"],
            "feed_forward": info["ffn"],
            "tie_word_embeddings": not info["untied"],
            "deltanet_heads": info["deltanet_heads"],
            "deltanet_head_dim": info["deltanet_head_dim"],
            "deltanet_conv": info["deltanet_conv"],
            "allow_neg_eigval": info["allow_neg_eigval"],
        },
        "tensors": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_dir


# ------------------------------------------------------------------ Ostrom Option A WebGPU Q4_0 Export

DEFAULT_OSTROM_F16_PATTERNS: tuple[str, ...] = (
    ".mhc",
    ".res1",
    ".res2",
    "res_f",
    ".forget_proj",
    ".A_log",
    ".dt_bias",
    ".vmix",
    ".g_a",
    ".g_b",
    "norm",
    ".bias",
)

OSTROM_F32_DYNAMICS_SUFFIXES: tuple[str, ...] = (
    ".A_log",
    ".dt_bias",
    ".vmix",
)


def is_ostrom_option_a_spec(spec: dict) -> bool:
    """Return True if `spec` describes an Ostrom Option A architecture (mHC / AttnRes / KDA / GDN-2 / FoX)."""
    m = spec.get("model") or {}
    if bool(m.get("mhc")) or bool(m.get("attn_res")) or bool(m.get("attn_forget_gate")):
        return True
    if m.get("mixer") in ("kda", "gdn2"):
        return True
    layout = m.get("layout") if isinstance(m.get("layout"), list) else []
    for entry in layout:
        if not isinstance(entry, dict):
            continue
        if entry.get("mixer") in ("kda", "gdn2") or bool(entry.get("attn_forget_gate")):
            return True
    return False


def _refuse_ostrom_unsupported(spec: dict, weights: dict[str, np.ndarray], what: str) -> None:
    """Refuse unsupported mechanisms (MoE, MLA, sparse attn, sinks, PaTH, log-linear, muP) while permitting
    Ostrom Option A components (`kda`, `gdn2`, `attn_forget_gate`, `nope`, `mhc`, `attn_res`)."""
    m = spec.get("model") or {}
    layout = m.get("layout") if isinstance(m.get("layout"), list) else []
    layout_mixers = {str(entry.get("mixer") or "") for entry in layout if isinstance(entry, dict)}
    layout_pos = {str(entry.get("positions") or "") for entry in layout if isinstance(entry, dict)}
    for name, found in (
        (
            "mixture of experts (model.feed_forward: moe)",
            m.get("feed_forward") == "moe" or any(".mlp.router." in k or ".mlp.experts." in k for k in weights),
        ),
        ("multi-head latent attention (mixer mla)", any(".attn.kv_down." in k for k in weights)),
        ("sparse attention (model.sparse_attn)", any(".indexer." in k for k in weights)),
        ("learned attention sinks (model.attn_sink)", m.get("attn_sink") not in (None, False) or any(k.endswith(".sinks") for k in weights)),
        ("PaTH positions (positions: path)", m.get("positions") == "path" or "path" in layout_pos or any(".w_path." in k for k in weights)),
        (
            "log-linear attention (mixer log_linear)",
            m.get("mixer") in ("log_linear", "log_linear_gdn")
            or bool(layout_mixers & {"log_linear", "log_linear_gdn"})
            or any(".log_linear." in k or ".level_proj." in k for k in weights),
        ),
        ("muP scaling (model.mup)", bool(m.get("mup"))),
    ):
        if found:
            raise ValueError(f"{what} does not support {name}: export refused to avoid silently emitting a mismatched model")


def _infer_ostrom_architecture(spec: dict, weights: dict[str, np.ndarray]) -> dict:
    """Derive exact Ostrom Option A architecture metadata from `spec` & real `GPTExt` state_dict keys."""
    m = spec.get("model") or {}
    e = components.ext_switches(m)
    info = _resolved_cfg(spec, weights)
    n_layers = info["layers"]
    layout = m.get("layout") if isinstance(m.get("layout"), list) else []

    layer_types: list[str] = []
    fox_layers: list[int] = []
    for i in range(n_layers):
        entry_mixer = str(layout[i].get("mixer") or "") if (i < len(layout) and isinstance(layout[i], dict)) else ""
        if f"layers.{i}.gdn2.qkv.weight" in weights:
            layer_types.append("gdn2")
        elif f"layers.{i}.delta.qkv.weight" in weights:
            layer_types.append("kda" if (entry_mixer == "kda" or m.get("mixer") == "kda") else "linear_attention")
        elif f"layers.{i}.attn.q_proj.weight" in weights or f"layers.{i}.attn.qkv.weight" in weights:
            if f"layers.{i}.attn.forget_proj.weight" in weights:
                layer_types.append("nope_fox")
                fox_layers.append(i)
            else:
                layer_types.append("full_attention")
        else:
            raise ValueError(f"Unsupported layer {i} in Ostrom Option A export (expected delta, gdn2, or attention)")

    dn_cfg = e.get("deltanet") or {}
    first_kda = next((i for i, t in enumerate(layer_types) if t in ("kda", "linear_attention")), None)
    first_gdn2 = next((i for i, t in enumerate(layer_types) if t == "gdn2"), None)
    if first_kda is not None:
        prefix = f"layers.{first_kda}.delta"
        if f"{prefix}.b_proj.weight" in weights and weights[f"{prefix}.b_proj.weight"].ndim == 2:
            dn_heads = int(weights[f"{prefix}.b_proj.weight"].shape[0])
        else:
            dn_heads = int(weights[f"{prefix}.A_log"].shape[0])
        dn_head_dim = int(weights[f"{prefix}.norm.weight"].shape[0])
        dn_conv = int(weights[f"{prefix}.conv_w"].shape[1])
    elif first_gdn2 is not None:
        prefix = f"layers.{first_gdn2}.gdn2"
        dn_head_dim = int(weights[f"{prefix}.norm.weight"].shape[0])
        dn_heads = max(1, int(weights[f"{prefix}.A_log"].shape[0]) // max(1, dn_head_dim))
        dn_conv = int(weights[f"{prefix}.conv_w"].shape[1])
    else:
        dn_heads = int(dn_cfg.get("heads") or info["heads"])
        dn_head_dim = int(dn_cfg.get("head_dim") or info["head_dim"])
        dn_conv = int(dn_cfg.get("d_conv", 4))

    allow_neg_eigval = bool(dn_cfg.get("allow_neg_eigval", False)) or any(
        bool((entry.get("deltanet") or {}).get("allow_neg_eigval", False))
        for entry in layout
        if isinstance(entry, dict)
    )

    first_attn = next((i for i, t in enumerate(layer_types) if t in ("nope_fox", "full_attention")), None)
    if first_attn is not None:
        has_qk_norm = f"layers.{first_attn}.attn.q_norm.weight" in weights
        has_val_res = any(f"layers.{i}.attn.vmix" in weights for i in range(n_layers))
        if f"layers.{first_attn}.attn.q_proj.weight" in weights:
            q_out = int(weights[f"layers.{first_attn}.attn.q_proj.weight"].shape[0])
            k_out = int(weights[f"layers.{first_attn}.attn.k_proj.weight"].shape[0])
            hd = int(weights[f"layers.{first_attn}.attn.q_norm.weight"].shape[0]) if has_qk_norm else info["head_dim"]
            attn_heads = q_out // hd
            attn_kv_heads = k_out // hd
        else:
            qkv_out = int(weights[f"layers.{first_attn}.attn.qkv.weight"].shape[0])
            hd = int(weights[f"layers.{first_attn}.attn.q_norm.weight"].shape[0]) if has_qk_norm else info["head_dim"]
            attn_heads = (qkv_out // 3) // hd
            attn_kv_heads = attn_heads
        has_gate_proj = f"layers.{first_attn}.attn.gate_proj.weight" in weights
        attn_gate = str(e.get("attn_gate") or m.get("attn_gate") or ("softplus" if has_gate_proj else "")) or None
    else:
        has_qk_norm = info["qk_norm"]
        has_val_res = bool(m.get("value_residual", False))
        attn_heads = info["heads"]
        attn_kv_heads = info["kv_heads"]
        hd = info["head_dim"]
        attn_gate = str(e.get("attn_gate") or m.get("attn_gate") or "") or None

    positions = str(e.get("positions") or m.get("positions") or "nope")
    if first_attn is not None and first_attn < len(layout) and isinstance(layout[first_attn], dict):
        if layout[first_attn].get("positions"):
            positions = str(layout[first_attn]["positions"])

    mhc_cfg: dict | None = None
    has_mhc = bool(m.get("mhc")) or any(".mhc1." in k or ".mhc2." in k for k in weights)
    if has_mhc:
        raw_mhc = m.get("mhc") if isinstance(m.get("mhc"), dict) else {}
        inferred_streams = next(
            (int(weights[k].shape[0]) for k in sorted(weights) if k.endswith(".mhc1.b_pre")),
            4,
        )
        mhc_cfg = {
            "streams": int(raw_mhc.get("streams") or inferred_streams),
            "sinkhorn_iters": int(raw_mhc.get("sinkhorn_iters") or 20),
        }

    attn_res_cfg: dict | None = None
    has_attn_res = bool(m.get("attn_res")) or any(
        k in ("res_f", "res_f_norm.weight") or k.endswith((".res1", ".res2", ".res1_norm.weight", ".res2_norm.weight"))
        for k in weights
    )
    if has_attn_res:
        raw_ar = m.get("attn_res") if isinstance(m.get("attn_res"), dict) else {}
        attn_res_cfg = {"block": int(raw_ar.get("block") or 4)}

    return {
        **info,
        "layer_types": layer_types,
        "fox_layers": fox_layers,
        "mhc": mhc_cfg,
        "attn_res": attn_res_cfg,
        "heads": attn_heads,
        "kv_heads": attn_kv_heads,
        "head_dim": hd,
        "qk_norm": has_qk_norm,
        "value_residual": has_val_res,
        "attn_gate": attn_gate,
        "positions": positions,
        "deltanet_heads": dn_heads,
        "deltanet_head_dim": dn_head_dim,
        "deltanet_conv": dn_conv,
        "allow_neg_eigval": allow_neg_eigval,
    }


def _ostrom_tensor_storage(
    name: str,
    arr: np.ndarray,
    tensor_gs: int,
    *,
    f16_patterns: tuple[str, ...] = DEFAULT_OSTROM_F16_PATTERNS,
    keep_embeddings_fp16: bool = False,
) -> str:
    """Choose exact storage dtype (`f32`, `f16`, or `q4_0`) for an Ostrom Option A tensor."""
    if name.endswith(OSTROM_F32_DYNAMICS_SUFFIXES):
        return "f32"
    if keep_embeddings_fp16 and name in ("tok.weight", "head.weight"):
        return "f16"
    if any(pat in name for pat in f16_patterns):
        return "f16"
    if arr.ndim == 2 and arr.shape[1] >= tensor_gs and arr.shape[1] % tensor_gs == 0:
        return "q4_0"
    return "f16"


def export_webgpu_ostrom_q4(
    spec: dict,
    weights: dict[str, np.ndarray],
    out_dir: Path,
    *,
    group_size: int | None = None,
    scale_dtype: str = "f16",
    group_size_overrides: dict[str, int] | None = None,
    keep_embeddings_fp16: bool = False,
    f16_patterns: tuple[str, ...] = DEFAULT_OSTROM_F16_PATTERNS,
) -> Path:
    """Export an Ostrom Option A checkpoint (`mHC`, `Block AttnRes`, `KDA`, `GDN-2`, `NoPE-FoX`) as WebGPU Q4_0.

    - Refuses MoE, MLA, sparse attention, attention sinks, PaTH, log-linear attention, and muP.
    - Strips training-only `mtp.*` and `mtp_heads.*` tensors cleanly.
    - Stores `1D` dynamics (`.A_log`, `.dt_bias`, `.vmix`) in exact `f32`.
    - Stores `DEFAULT_OSTROM_F16_PATTERNS` (and non-2D / non-divisible tensors) in exact `f16`.
    - Packs all large 2D linear projections in 16-byte-aligned `q4_0` with `f16` (or `f32`) scales.
    - Writes `manifest.json` with `"format": "nothingup-ostrom-q4-v1"`.
    """
    if scale_dtype not in ("f32", "f16"):
        raise ValueError(f"scale_dtype must be 'f32' or 'f16', got {scale_dtype!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    infer_weights = {k: v for k, v in weights.items() if not k.startswith(("mtp.", "mtp_heads."))}
    _refuse_ostrom_unsupported(spec, infer_weights, "export_webgpu_ostrom_q4")
    info = _infer_ostrom_architecture(spec, infer_weights)

    resolved_gs = qat_group_size(spec, group_size)
    buf = bytearray()
    entries: dict[str, dict] = {}
    keep_f16_tensors: list[str] = []
    keep_f32_tensors: list[str] = []
    scale_np_dtype = "<f2" if scale_dtype == "f16" else "<f4"

    def _align16() -> int:
        rem = len(buf) % 16
        if rem:
            buf.extend(b"\x00" * (16 - rem))
        return len(buf)

    for name in sorted(infer_weights.keys()):
        arr = np.asarray(infer_weights[name], dtype=np.float32)
        tensor_gs = _resolve_group_size(name, resolved_gs, group_size_overrides)
        if tensor_gs <= 0 or tensor_gs % 8 != 0:
            raise ValueError(f"Invalid group_size={tensor_gs} for tensor {name!r} (must be positive multiple of 8)")
        storage = _ostrom_tensor_storage(
            name,
            arr,
            tensor_gs,
            f16_patterns=f16_patterns,
            keep_embeddings_fp16=keep_embeddings_fp16,
        )
        if storage == "f32":
            data_off = _align16()
            f_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            buf.extend(f_bytes)
            keep_f32_tensors.append(name)
            entries[name] = {
                "dtype": "f32",
                "shape": list(arr.shape),
                "offset": data_off,
                "bytes": len(f_bytes),
            }
        elif storage == "f16":
            data_off = _align16()
            f16_bytes = np.ascontiguousarray(arr, dtype="<f2").tobytes()
            buf.extend(f16_bytes)
            keep_f16_tensors.append(name)
            entries[name] = {
                "dtype": "f16",
                "shape": list(arr.shape),
                "offset": data_off,
                "bytes": len(f16_bytes),
            }
        else:
            packed, scales = pack_q4_0(arr, group_size=tensor_gs, scale_dtype=scale_dtype)
            data_off = _align16()
            p_bytes = np.ascontiguousarray(packed, dtype="<u4").tobytes()
            buf.extend(p_bytes)
            scales_off = _align16()
            s_bytes = np.ascontiguousarray(scales, dtype=scale_np_dtype).tobytes()
            buf.extend(s_bytes)
            entries[name] = {
                "dtype": "q4_0",
                "shape": list(arr.shape),
                "group_size": tensor_gs,
                "scales_dtype": scale_dtype,
                "offset": data_off,
                "bytes": len(p_bytes),
                "scales_offset": scales_off,
                "scales_bytes": len(s_bytes),
            }

    (out_dir / "weights.bin").write_bytes(bytes(buf))
    manifest = {
        "format": "nothingup-ostrom-q4-v1",
        "group_size": resolved_gs,
        "scales_dtype": scale_dtype,
        "total_bytes": len(buf),
        "keep_f16_tensors": keep_f16_tensors,
        "keep_f32_tensors": keep_f32_tensors,
        "model": {
            "vocab_size": info["vocab"],
            "hidden_size": info["width"],
            "intermediate_size": info["intermediate"],
            "num_hidden_layers": info["layers"],
            "layer_types": info["layer_types"],
            "fox_layers": info["fox_layers"],
            "mhc": info["mhc"],
            "attn_res": info["attn_res"],
            "num_attention_heads": info["heads"],
            "num_key_value_heads": info["kv_heads"],
            "kv_heads": info["kv_heads"],
            "head_dim": info["head_dim"],
            "max_position_embeddings": info["context"],
            "rms_norm_eps": 1e-5,
            "positions": info["positions"],
            "rope_theta": info["rope_base"],
            "qk_norm": info["qk_norm"],
            "value_residual": info["value_residual"],
            "attn_gate": info["attn_gate"],
            "feed_forward": info["ffn"],
            "tie_word_embeddings": not info["untied"],
            "deltanet_heads": info["deltanet_heads"],
            "deltanet_head_dim": info["deltanet_head_dim"],
            "deltanet_conv": info["deltanet_conv"],
            "allow_neg_eigval": info["allow_neg_eigval"],
        },
        "tensors": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_dir


# Backwards-compatible legacy aliases for pre-rename scripts & charters
DEFAULT_HARGRAVE_F16_PATTERNS = DEFAULT_OSTROM_F16_PATTERNS
HARGRAVE_F32_DYNAMICS_SUFFIXES = OSTROM_F32_DYNAMICS_SUFFIXES
is_hargrave_option_a_spec = is_ostrom_option_a_spec
_hargrave_tensor_storage = _ostrom_tensor_storage
_refuse_hargrave_unsupported = _refuse_ostrom_unsupported
_infer_hargrave_architecture = _infer_ostrom_architecture
export_webgpu_hargrave_q4 = export_webgpu_ostrom_q4


# ------------------------------------------------------------------ Ostrom-384M-Q8 Desktop Export (Fix #6A)


def pack_q8_0(
    arr: np.ndarray,
    *,
    group_size: int = 32,
    scale_dtype: str = "f16",
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a 2D float weight `(N, K)` into symmetric group-wise Q8_0 (`int8` in `[-127, 127]` + `f16`/`f32` scales)."""
    if scale_dtype not in ("f16", "f32"):
        raise ValueError(f"scale_dtype must be 'f16' or 'f32', got {scale_dtype!r}")
    w = np.asarray(arr, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"pack_q8_0 expects 2D weight, got shape {w.shape}")
    N, K = w.shape
    if group_size <= 0 or K % group_size != 0:
        raise ValueError(f"K={K} must be divisible by group_size={group_size} (positive integer)")
    G = K // group_size
    blocks = w.reshape(N, G, group_size)
    max_abs = np.max(np.abs(blocks), axis=-1)
    scales_f32 = (max_abs / 127.0).astype(np.float32)
    inv_scales = np.zeros_like(scales_f32)
    np.divide(1.0, scales_f32, out=inv_scales, where=scales_f32 > 0.0)
    q = np.clip(np.rint(blocks * inv_scales[..., None]), -127, 127).astype(np.int8)
    packed = np.ascontiguousarray(q.reshape(N, K), dtype=np.int8)
    scales = scales_f32.astype(np.float16) if scale_dtype == "f16" else scales_f32
    return packed, np.ascontiguousarray(scales)


def unpack_q8_0(
    packed: np.ndarray,
    scales: np.ndarray,
    *,
    group_size: int = 32,
) -> np.ndarray:
    """Dequantise symmetric group-wise Q8_0 `(int8, f16/f32 scales)` back to float32."""
    p = np.asarray(packed, dtype=np.int8)
    s = np.asarray(scales, dtype=np.float32)
    if p.ndim != 2:
        raise ValueError(f"unpack_q8_0 expects 2D packed array, got shape {p.shape}")
    N, K = p.shape
    if group_size <= 0 or K % group_size != 0:
        raise ValueError(f"K={K} must be divisible by group_size={group_size} (positive integer)")
    blocks = p.reshape(N, K // group_size, group_size).astype(np.float32)
    return (blocks * s[..., None]).reshape(N, K)


def export_ostrom_q8(
    spec: dict,
    weights: dict[str, np.ndarray],
    out_dir: Path,
    *,
    group_size: int = 32,
    scale_dtype: str = "f16",
    keep_embeddings_fp16: bool = False,
    f16_patterns: tuple[str, ...] = DEFAULT_OSTROM_F16_PATTERNS,
) -> Path:
    """Export an Ostrom Option A checkpoint (`mHC`, `Block AttnRes`, `KDA`, `GDN-2`, `NoPE-FoX`) as desktop Q8_0.

    Mirrors `export_webgpu_ostrom_q4`:
    - Refuses unsupported architectures (`_refuse_ostrom_unsupported`).
    - Drops training-only `mtp.*` and `mtp_heads.*` tensors.
    - Stores `.A_log`, `.dt_bias`, `.vmix` in exact `f32`.
    - Stores `DEFAULT_OSTROM_F16_PATTERNS` (and non-2D / non-divisible tensors) in exact `f16`.
    - Packs all remaining 2D linear weights (including `tok.weight` unless `keep_embeddings_fp16=True`)
      in 16-byte-aligned `q8_0` (`int8` + `f16`/`f32` scales).
    - Writes `weights.bin` + `manifest.json` with `"format": "nothingup-ostrom-q8-v1"`.
    """
    if scale_dtype not in ("f32", "f16"):
        raise ValueError(f"scale_dtype must be 'f32' or 'f16', got {scale_dtype!r}")
    if group_size <= 0:
        raise ValueError(f"Invalid group_size={group_size} (must be positive)")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    infer_weights = {k: v for k, v in weights.items() if not k.startswith(("mtp.", "mtp_heads."))}
    _refuse_ostrom_unsupported(spec, infer_weights, "export_ostrom_q8")
    info = _infer_ostrom_architecture(spec, infer_weights)

    buf = bytearray()
    entries: dict[str, dict] = {}
    keep_f16_tensors: list[str] = []
    keep_f32_tensors: list[str] = []
    scale_np_dtype = "<f2" if scale_dtype == "f16" else "<f4"

    def _align16() -> int:
        rem = len(buf) % 16
        if rem:
            buf.extend(b"\x00" * (16 - rem))
        return len(buf)

    for name in sorted(infer_weights.keys()):
        arr = np.asarray(infer_weights[name], dtype=np.float32)
        storage = _ostrom_tensor_storage(
            name,
            arr,
            group_size,
            f16_patterns=f16_patterns,
            keep_embeddings_fp16=keep_embeddings_fp16,
        )
        if storage == "f32":
            data_off = _align16()
            f_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            buf.extend(f_bytes)
            keep_f32_tensors.append(name)
            entries[name] = {
                "dtype": "f32",
                "shape": list(arr.shape),
                "offset": data_off,
                "bytes": len(f_bytes),
            }
        elif storage == "f16":
            data_off = _align16()
            f16_bytes = np.ascontiguousarray(arr, dtype="<f2").tobytes()
            buf.extend(f16_bytes)
            keep_f16_tensors.append(name)
            entries[name] = {
                "dtype": "f16",
                "shape": list(arr.shape),
                "offset": data_off,
                "bytes": len(f16_bytes),
            }
        else:
            packed, scales = pack_q8_0(arr, group_size=group_size, scale_dtype=scale_dtype)
            data_off = _align16()
            p_bytes = np.ascontiguousarray(packed, dtype="i1").tobytes()
            buf.extend(p_bytes)
            scales_off = _align16()
            s_bytes = np.ascontiguousarray(scales, dtype=scale_np_dtype).tobytes()
            buf.extend(s_bytes)
            entries[name] = {
                "dtype": "q8_0",
                "shape": list(arr.shape),
                "group_size": int(group_size),
                "scales_dtype": scale_dtype,
                "offset": data_off,
                "bytes": len(p_bytes),
                "scales_offset": scales_off,
                "scales_bytes": len(s_bytes),
            }

    (out_dir / "weights.bin").write_bytes(bytes(buf))
    manifest = {
        "format": "nothingup-ostrom-q8-v1",
        "group_size": int(group_size),
        "scales_dtype": scale_dtype,
        "total_bytes": len(buf),
        "keep_f16_tensors": keep_f16_tensors,
        "keep_f32_tensors": keep_f32_tensors,
        "model": {
            "vocab_size": info["vocab"],
            "hidden_size": info["width"],
            "intermediate_size": info["intermediate"],
            "num_hidden_layers": info["layers"],
            "layer_types": info["layer_types"],
            "fox_layers": info["fox_layers"],
            "mhc": info["mhc"],
            "attn_res": info["attn_res"],
            "num_attention_heads": info["heads"],
            "num_key_value_heads": info["kv_heads"],
            "kv_heads": info["kv_heads"],
            "head_dim": info["head_dim"],
            "max_position_embeddings": info["context"],
            "rms_norm_eps": 1e-5,
            "positions": info["positions"],
            "rope_theta": info["rope_base"],
            "qk_norm": info["qk_norm"],
            "value_residual": info["value_residual"],
            "attn_gate": info["attn_gate"],
            "feed_forward": info["ffn"],
            "tie_word_embeddings": not info["untied"],
            "deltanet_heads": info["deltanet_heads"],
            "deltanet_head_dim": info["deltanet_head_dim"],
            "deltanet_conv": info["deltanet_conv"],
            "allow_neg_eigval": info["allow_neg_eigval"],
        },
        "tensors": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_dir


# ------------------------------------------------------------------ Ostrom HuggingFace trust_remote_code Export (Fix #6B)

_CONFIGURATION_OSTROM_PY = '''"""Configuration for Nothing Up Ostrom hybrid mHC + Block AttnRes + KDA + GDN-2 + NoPE-FoX models."""

from __future__ import annotations

from transformers import PretrainedConfig


class OstromConfig(PretrainedConfig):
    """Configuration for Nothing Up Ostrom-Synthesis (`trust_remote_code=True`)."""

    model_type = "ostrom"

    def __init__(
        self,
        vocab_size: int = 100278,
        hidden_size: int = 1024,
        intermediate_size: int = 2731,
        num_hidden_layers: int = 24,
        layer_types: list[str] | None = None,
        ostrom_layer_types: list[str] | None = None,
        fox_layers: list[int] | None = None,
        num_attention_heads: int = 8,
        num_key_value_heads: int | None = 2,
        head_dim: int | None = 128,
        max_position_embeddings: int = 8192,
        rms_norm_eps: float = 1e-5,
        positions: str = "nope",
        rope_theta: float = 10000.0,
        qk_norm: bool = True,
        value_residual: bool = True,
        attn_gate: str | None = "softplus",
        attn_forget_gate: bool = True,
        attn_forget_bias: bool = False,
        feed_forward: str = "swiglu",
        tie_word_embeddings: bool = True,
        deltanet_heads: int = 8,
        deltanet_head_dim: int = 128,
        deltanet_conv: int = 4,
        allow_neg_eigval: bool = False,
        gdn2_heads: int | None = None,
        gdn2_head_dim: int | None = None,
        gdn2_conv: int | None = None,
        gdn2_allow_neg_eigval: bool = True,
        mhc: dict | None = None,
        attn_res: dict | None = None,
        bos_token_id: int = 1,
        eos_token_id: int | list[int] = 2,
        pad_token_id: int = 0,
        use_cache: bool = True,
        **kwargs,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        if ostrom_layer_types is None:
            if layer_types is not None:
                ostrom_layer_types = [str(t) for t in layer_types]
            else:
                pattern = ("kda", "gdn2", "kda", "nope_fox")
                ostrom_layer_types = [pattern[i % 4] for i in range(self.num_hidden_layers)]
        self.ostrom_layer_types = [str(t) for t in ostrom_layer_types]
        # Normalize `layer_types` to transformers-5 standard names so strict dataclass validation passes
        hf_map = {"kda": "linear_attention", "gdn2": "linear_attention", "deltanet": "linear_attention", "nope_fox": "full_attention", "attention": "full_attention"}
        src_types = layer_types if layer_types is not None else self.ostrom_layer_types
        self.layer_types = [hf_map.get(str(t), str(t)) for t in src_types]
        if fox_layers is None:
            fox_layers = [i for i, t in enumerate(self.ostrom_layer_types) if t == "nope_fox"]
        self.fox_layers = [int(i) for i in fox_layers]
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads or num_attention_heads)
        self.head_dim = int(head_dim or (self.hidden_size // self.num_attention_heads))
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.positions = str(positions)
        self.rope_theta = float(rope_theta)
        self.qk_norm = bool(qk_norm)
        self.value_residual = bool(value_residual)
        self.attn_gate = str(attn_gate) if attn_gate else None
        self.attn_forget_gate = bool(attn_forget_gate)
        self.attn_forget_bias = bool(attn_forget_bias)
        self.feed_forward = str(feed_forward)
        self.deltanet_heads = int(deltanet_heads)
        self.deltanet_head_dim = int(deltanet_head_dim)
        self.deltanet_conv = int(deltanet_conv)
        self.allow_neg_eigval = bool(allow_neg_eigval)
        self.gdn2_heads = int(gdn2_heads) if gdn2_heads is not None else int(deltanet_heads)
        self.gdn2_head_dim = int(gdn2_head_dim) if gdn2_head_dim is not None else int(deltanet_head_dim)
        self.gdn2_conv = int(gdn2_conv) if gdn2_conv is not None else int(deltanet_conv)
        self.gdn2_allow_neg_eigval = bool(gdn2_allow_neg_eigval)
        self.mhc = dict(mhc) if isinstance(mhc, dict) else None
        self.attn_res = dict(attn_res) if isinstance(attn_res, dict) else None
        self.use_cache = bool(use_cache)
        kwargs.setdefault("bos_token_id", bos_token_id)
        kwargs.setdefault("eos_token_id", eos_token_id)
        kwargs.setdefault("pad_token_id", pad_token_id)
        kwargs.setdefault("tie_word_embeddings", tie_word_embeddings)
        kwargs.setdefault("use_cache", self.use_cache)
        super().__init__(**kwargs)
'''

_MODELING_OSTROM_PY = '''"""Self-contained PyTorch / Hugging Face implementation of Nothing Up Ostrom-Synthesis.

Implements exact mathematical parity with `nothingup.kernel.models.gpt_torch_ext.GPTExt`:
- DeepSeek Manifold-Constrained Hyper-Connections (`mHC`, Sinkhorn-Knopp in FP32 log-domain)
- Block Attention Residuals (`AttnRes`, collapsed-shelf and per-stream with optional express lane)
- Kimi Delta Attention (`KDA`, channel-wise decay delta rule)
- Gated DeltaNet-2 (`GDN-2`, decoupled channel-wise erase and write gates)
- NoPE / RoPE GQA Attention with FoX Forgetting Gate (`forget_proj`), QK-Norm, Value Residual, Softplus/Sigmoid Gate
- SwiGLU / GeGLU / ReLU2 / GELU FFN and tied/untied embeddings with native `use_cache` decoding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_ostrom import OstromConfig
except ImportError:
    from configuration_ostrom import OstromConfig


def _softplus_gate(x: torch.Tensor) -> torch.Tensor:
    return torch.log1p(torch.exp(x.float() * math.log(2.0))) / math.log(2.0)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _sinkhorn_knopp(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    log_m = logits.float()
    log_m = log_m - log_m.amax(dim=(-2, -1), keepdim=True)
    for _ in range(iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


def _res_mix(
    query: torch.Tensor,
    norm: nn.Module,
    sources: list[torch.Tensor],
    *,
    output_norm: nn.Module | None = None,
) -> torch.Tensor:
    v = torch.stack(sources)
    logits = torch.einsum("d,sbtd->sbt", query.float(), norm(v).float())
    probs = torch.softmax(logits, dim=0)
    out = torch.einsum("sbt,sbtd->btd", probs, v.float()).to(v.dtype)
    if output_norm is not None:
        out = output_norm(out)
    return out


def _per_stream_res_mix(
    queries: torch.Tensor,
    norm: nn.Module,
    shelves: list[torch.Tensor],
    *,
    express_lane: int | None = None,
) -> torch.Tensor:
    N = queries.shape[0]
    V = torch.stack(shelves, dim=0)
    K = norm(V).float()
    logits = (K * queries.float().view(1, 1, 1, N, -1)).sum(dim=-1)
    w = torch.softmax(logits, dim=0)
    out = (w.unsqueeze(-1) * V.float()).sum(dim=0).to(V.dtype)
    if express_lane is not None:
        if N == 1:
            return shelves[-1]
        parts = [
            shelves[-1][:, :, express_lane : express_lane + 1, :]
            if i == express_lane
            else out[:, :, i : i + 1, :]
            for i in range(N)
        ]
        out = torch.cat(parts, dim=-2)
    return out


@dataclass
class _LayerState:
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    attn_g: torch.Tensor | None = None
    delta_conv_state: torch.Tensor | None = None
    delta_state: torch.Tensor | None = None


class OstromCache:
    """Hybrid KV + FoX + KDA + GDN-2 recurrent cache for autoregressive `.generate()`."""

    def __init__(self, num_layers: int) -> None:
        self.layers: list[_LayerState] = [_LayerState() for _ in range(num_layers)]
        self._seen_tokens: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        for st in self.layers:
            if st.k is not None:
                return int(st.k.shape[2])
        return self._seen_tokens

    def get_max_cache_shape(self) -> int | None:
        return None

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def __len__(self) -> int:
        return len(self.layers)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class _RoPE(nn.Module):
    def __init__(self, dims: int, base: float = 10000.0) -> None:
        super().__init__()
        self.dims = dims
        self.base = float(base)

    def forward(self, x: torch.Tensor, offset: int = 0, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        T, half = x.shape[-2], self.dims // 2
        inv = self.base ** (-torch.arange(half, dtype=torch.float32, device=x.device) * 2.0 / self.dims)
        if position_ids is not None:
            ang = position_ids.float().unsqueeze(-1) * inv[None, None, :]
            cos = ang.cos().to(x.dtype).unsqueeze(1)
            sin = ang.sin().to(x.dtype).unsqueeze(1)
        else:
            pos = torch.arange(offset, offset + T, dtype=torch.float32, device=x.device)
            ang = pos[:, None] * inv[None, :]
            cos = ang.cos().to(x.dtype)
            sin = ang.sin().to(x.dtype)
        a, b = x[..., :half], x[..., half : self.dims]
        rot = torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)
        return rot if self.dims == x.shape[-1] else torch.cat([rot, x[..., self.dims :]], dim=-1)


class _MHCSublayer(nn.Module):
    def __init__(self, width: int, streams: int = 4, sinkhorn_iters: int = 20, dynamic: bool = True, eps: float = 1e-5) -> None:
        super().__init__()
        self.width = int(width)
        self.streams = int(streams)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.dynamic = bool(dynamic)
        pre_init = math.log(1.0 / max(self.streams - 1, 1)) if self.streams > 1 else 4.0
        self.b_pre = nn.Parameter(torch.full((self.streams,), pre_init))
        self.b_post = nn.Parameter(torch.zeros(self.streams))
        self.b_res = nn.Parameter(torch.full((self.streams, self.streams), -4.0) + 8.0 * torch.eye(self.streams))
        if self.dynamic:
            self.alpha_pre = nn.Parameter(torch.tensor(0.01))
            self.alpha_post = nn.Parameter(torch.tensor(0.01))
            self.alpha_res = nn.Parameter(torch.tensor(0.01))
            self.norm = _RMSNorm(self.streams * self.width, eps=eps)
            self.proj = nn.Linear(self.streams * self.width, 2 * self.streams + self.streams * self.streams, bias=False)

    def coeffs(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead = X.shape[:-2]
        n = self.streams
        if self.dynamic:
            flat = self.norm(X.reshape(*lead, n * self.width))
            if flat.dtype != self.proj.weight.dtype and not torch.is_autocast_enabled():
                flat = flat.to(self.proj.weight.dtype)
            dyn = self.proj(flat).float()
            d_pre, d_post, d_res = dyn.split([n, n, n * n], dim=-1)
            h_pre = self.alpha_pre.float() * d_pre + self.b_pre.float()
            h_post = self.alpha_post.float() * d_post + self.b_post.float()
            h_res = self.alpha_res.float() * d_res.reshape(*lead, n, n) + self.b_res.float()
        else:
            h_pre = self.b_pre.float().expand(*lead, n)
            h_post = self.b_post.float().expand(*lead, n)
            h_res = self.b_res.float().expand(*lead, n, n)
        return torch.sigmoid(h_pre), 2.0 * torch.sigmoid(h_post), _sinkhorn_knopp(h_res, iters=self.sinkhorn_iters)

    def read(self, X: torch.Tensor, pre: torch.Tensor, *, output_norm: nn.Module | None = None) -> torch.Tensor:
        h = (X.float() * pre.float().unsqueeze(-1)).sum(dim=-2).to(X.dtype)
        return output_norm(h) if output_norm is not None else h

    def write(self, X: torch.Tensor, branch: torch.Tensor, post: torch.Tensor, mixing: torch.Tensor) -> torch.Tensor:
        mixed = torch.einsum("...nm,...md->...nd", mixing.float(), X.float())
        update = post.float().unsqueeze(-1) * branch.float().unsqueeze(-2)
        return (mixed + update).to(X.dtype)


class _Attention(nn.Module):
    def __init__(self, cfg: OstromConfig, *, use_forget_gate: bool = False) -> None:
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.use_forget_gate = bool(use_forget_gate)
        hd = self.head_dim
        if self.kv_heads == self.heads:
            self.qkv = nn.Linear(cfg.hidden_size, 3 * self.heads * hd, bias=False)
        else:
            self.q_proj = nn.Linear(cfg.hidden_size, self.heads * hd, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, self.kv_heads * hd, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, self.kv_heads * hd, bias=False)
        if self.use_forget_gate:
            self.forget_proj = nn.Linear(cfg.hidden_size, self.heads, bias=bool(cfg.attn_forget_bias))
        self.proj = nn.Linear(self.heads * hd, cfg.hidden_size, bias=False)
        self.rope = _RoPE(hd, base=cfg.rope_theta) if cfg.positions == "rope" else None
        if cfg.qk_norm:
            self.q_norm = _RMSNorm(hd, eps=cfg.rms_norm_eps)
            self.k_norm = _RMSNorm(hd, eps=cfg.rms_norm_eps)
        self.value_residual = bool(cfg.value_residual)
        if self.value_residual:
            self.vmix = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
        self.attn_gate = cfg.attn_gate
        if self.attn_gate in ("softplus", "sigmoid"):
            self.gate_proj = nn.Linear(cfg.hidden_size, self.heads * hd, bias=False)
        self.scale = hd**-0.5

    def forward(
        self,
        x: torch.Tensor,
        v1: torch.Tensor | None = None,
        *,
        state: _LayerState | None = None,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        H, KV, hd = self.heads, self.kv_heads, self.head_dim
        if KV == H:
            q, k, v = torch.split(self.qkv(x), H * hd, dim=-1)
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.reshape(B, T, H, hd).transpose(1, 2)
        k = k.reshape(B, T, KV, hd).transpose(1, 2)
        v = v.reshape(B, T, KV, hd).transpose(1, 2)
        if hasattr(self, "q_norm"):
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q = self.rope(q, offset=offset, position_ids=position_ids)
            k = self.rope(k, offset=offset, position_ids=position_ids)
        own = v
        if self.value_residual and v1 is not None:
            vm = self.vmix.to(v.dtype)
            v = vm * v + (1.0 - vm) * v1
        cached = False
        if state is not None:
            if state.k is not None and state.v is not None:
                k = torch.cat([state.k, k], dim=2)
                v = torch.cat([state.v, v], dim=2)
                cached = True
            state.k = k
            state.v = v

        if self.use_forget_gate:
            forget_g = F.logsigmoid(self.forget_proj(x).float()).transpose(1, 2)
            if state is not None:
                if state.attn_g is not None:
                    forget_g = torch.cat([state.attn_g, forget_g], dim=2)
                state.attn_g = forget_g
            Tk = k.shape[2]
            k_rep = k.repeat_interleave(H // KV, dim=1) if KV != H else k
            v_rep = v.repeat_interleave(H // KV, dim=1) if KV != H else v
            gc = forget_g.cumsum(dim=-1)
            gc_q = gc[:, :, Tk - T : Tk]
            scores = torch.matmul(q.float() * self.scale, k_rep.float().transpose(-1, -2))
            scores = scores + (gc_q.unsqueeze(-1) - gc.unsqueeze(-2))
            q_pos = torch.arange(Tk - T, Tk, device=q.device)[:, None]
            k_pos = torch.arange(Tk, device=q.device)[None, :]
            allowed = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~(allowed & attn_mask), float("-inf"))
                else:
                    scores = scores.masked_fill(~allowed, float("-inf")) + attn_mask.float()
            else:
                scores = scores.masked_fill(~allowed, float("-inf"))
            y = torch.matmul(F.softmax(scores, dim=-1), v_rep.float()).to(v.dtype)
        else:
            is_causal = attn_mask is None and (T > 1) and not cached
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=self.scale, enable_gqa=(KV != H)
            )
        y = y.transpose(1, 2).reshape(B, T, H * hd)
        if self.attn_gate == "softplus":
            y = y * _softplus_gate(self.gate_proj(x)).to(y.dtype)
        elif self.attn_gate == "sigmoid":
            y = y * torch.sigmoid(self.gate_proj(x).float()).to(y.dtype)
        return self.proj(y), own


class _KDA(nn.Module):
    """Kimi Delta Attention (channel-wise decay delta rule) matching `gpt_torch_ext_ssm.DeltaNet(channel=True)`."""

    def __init__(self, cfg: OstromConfig) -> None:
        super().__init__()
        W = cfg.hidden_size
        self.H = cfg.deltanet_heads
        self.D = cfg.deltanet_head_dim
        self.K = cfg.deltanet_conv
        self.allow_neg_eigval = bool(cfg.allow_neg_eigval)
        inner = self.H * self.D
        self.qkv = nn.Linear(W, 3 * inner, bias=False)
        self.b_proj = nn.Linear(W, self.H, bias=False)
        self.a_proj = nn.Linear(W, inner, bias=False)
        self.z_proj = nn.Linear(W, inner, bias=False)
        self.conv_w = nn.Parameter(torch.zeros(3 * inner, self.K, 1))
        self.conv_b = nn.Parameter(torch.zeros(3 * inner))
        self.A_log = nn.Parameter(torch.zeros(inner))
        self.dt_bias = nn.Parameter(torch.zeros(inner))
        self.norm = _RMSNorm(self.D, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(inner, W, bias=False)

    def forward(self, x: torch.Tensor, *, state: _LayerState | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        H, D, K = self.H, self.D, self.K
        conv_dim = 3 * H * D
        raw_qkv = self.qkv(x)
        if state is not None and state.delta_conv_state is not None:
            conv_in = torch.cat([state.delta_conv_state, raw_qkv.transpose(1, 2)], dim=-1)
        else:
            conv_in = F.pad(raw_qkv.transpose(1, 2), (K - 1, 0))
        if state is not None:
            state.delta_conv_state = conv_in[:, :, -(K - 1) :] if K > 1 else conv_in[:, :, :0]
        qkv = F.silu(
            F.conv1d(conv_in, self.conv_w.reshape(conv_dim, 1, K), self.conv_b, groups=conv_dim).transpose(1, 2)
        )
        q, k, v = (a.reshape(B, T, H, D) for a in torch.chunk(qkv, 3, dim=-1))
        q, k, v = _l2norm(q.float()) * (D**-0.5), _l2norm(k.float()), v.float()
        beta_scale = 2.0 if self.allow_neg_eigval else 1.0
        beta = beta_scale * torch.sigmoid(self.b_proj(x).float())
        g = torch.clamp(-torch.exp(self.A_log.float()) * F.softplus(self.a_proj(x).float() + self.dt_bias.float()), min=-0.5)
        g = g.reshape(B, T, H, D)

        S = (
            state.delta_state
            if (state is not None and state.delta_state is not None)
            else torch.zeros((B, H, D, D), dtype=torch.float32, device=x.device)
        )
        outs = []
        for t in range(T):
            S = torch.exp(g[:, t])[..., None] * S
            kv = (S * k[:, t][..., None]).sum(2)
            delta = (v[:, t] - kv) * beta[:, t][..., None]
            S = S + k[:, t][..., None] * delta[:, :, None, :]
            outs.append((S * q[:, t][..., None]).sum(2))
        if state is not None:
            state.delta_state = S
        o = torch.stack(outs, dim=1).to(x.dtype)
        z = self.z_proj(x).reshape(B, T, H, D)
        return self.out_proj((self.norm(o) * F.silu(z)).reshape(B, T, H * D))


class _GDN2(nn.Module):
    """Gated DeltaNet-2 matching `gpt_torch_ext_ssm_v2.GDN2`."""

    def __init__(self, cfg: OstromConfig) -> None:
        super().__init__()
        W = cfg.hidden_size
        self.H = cfg.gdn2_heads
        self.D = cfg.gdn2_head_dim
        self.K = cfg.gdn2_conv
        self.allow_neg_eigval = bool(cfg.gdn2_allow_neg_eigval)
        inner = self.H * self.D
        self.qkv = nn.Linear(W, 3 * inner, bias=False)
        self.b_proj = nn.Linear(W, inner, bias=False)
        self.w_proj = nn.Linear(W, inner, bias=False)
        self.a_proj = nn.Linear(W, inner, bias=False)
        self.z_proj = nn.Linear(W, inner, bias=False)
        self.conv_w = nn.Parameter(torch.zeros(3 * inner, self.K, 1))
        self.conv_b = nn.Parameter(torch.zeros(3 * inner))
        self.A_log = nn.Parameter(torch.zeros(inner))
        self.dt_bias = nn.Parameter(torch.zeros(inner))
        self.norm = _RMSNorm(self.D, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(inner, W, bias=False)

    def forward(self, x: torch.Tensor, *, state: _LayerState | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        H, D, K = self.H, self.D, self.K
        conv_dim = 3 * H * D
        raw_qkv = self.qkv(x)
        if state is not None and state.delta_conv_state is not None:
            conv_in = torch.cat([state.delta_conv_state, raw_qkv.transpose(1, 2)], dim=-1)
        else:
            conv_in = F.pad(raw_qkv.transpose(1, 2), (K - 1, 0))
        if state is not None:
            state.delta_conv_state = conv_in[:, :, -(K - 1) :] if K > 1 else conv_in[:, :, :0]
        qkv = F.silu(
            F.conv1d(conv_in, self.conv_w.reshape(conv_dim, 1, K), self.conv_b, groups=conv_dim).transpose(1, 2)
        )
        q, k, v = (a.reshape(B, T, H, D) for a in torch.chunk(qkv, 3, dim=-1))
        q, k, v = _l2norm(q.float()), _l2norm(k.float()), v.float()
        b_scale = 2.0 if self.allow_neg_eigval else 1.0
        b = (b_scale * torch.sigmoid(self.b_proj(x).float())).reshape(B, T, H, D)
        w = torch.sigmoid(self.w_proj(x).float()).reshape(B, T, H, D)
        g = torch.clamp(-torch.exp(self.A_log.float()) * F.softplus(self.a_proj(x).float() + self.dt_bias.float()), min=-5.0)
        g = g.reshape(B, T, H, D)
        scale = D**-0.5

        S = (
            state.delta_state
            if (state is not None and state.delta_state is not None)
            else torch.zeros((B, H, D, D), dtype=torch.float32, device=x.device)
        )
        outs = []
        for t in range(T):
            S = S * torch.exp(g[:, t])[..., None]
            erase = ((b[:, t] * k[:, t])[..., None] * S).sum(dim=2)
            v_new = w[:, t] * v[:, t] - erase
            S = S + k[:, t][..., None] * v_new[:, :, None, :]
            outs.append(((q[:, t] * scale)[..., None] * S).sum(dim=2))
        if state is not None:
            state.delta_state = S
        o = torch.stack(outs, dim=1).to(x.dtype)
        z = self.z_proj(x).reshape(B, T, H, D)
        return self.out_proj((self.norm(o) * F.silu(z)).reshape(B, T, H * D))


class _FFN(nn.Module):
    def __init__(self, width: int, hidden: int, kind: str = "swiglu") -> None:
        super().__init__()
        self.kind = kind
        if kind in ("swiglu", "geglu"):
            self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "swiglu":
            return self.down(F.silu(self.gate(x)) * self.up(x))
        if self.kind == "geglu":
            return self.down(F.gelu(self.gate(x), approximate="tanh") * self.up(x))
        if self.kind == "relu2":
            return self.down(F.relu(self.up(x)).square())
        return self.down(F.gelu(self.up(x), approximate="tanh"))


class _Block(nn.Module):
    def __init__(self, cfg: OstromConfig, kind: str, *, is_fox: bool = False) -> None:
        super().__init__()
        self.kind = kind
        self.ln1 = _RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attn = _Attention(cfg, use_forget_gate=is_fox) if kind in ("nope_fox", "full_attention", "attention") else None
        self.delta = _KDA(cfg) if kind in ("kda", "linear_attention", "deltanet") else None
        self.gdn2 = _GDN2(cfg) if kind == "gdn2" else None
        self.ln2 = _RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = _FFN(cfg.hidden_size, cfg.intermediate_size, cfg.feed_forward)
        self.mhc_cfg = cfg.mhc
        self.mhc = bool(self.mhc_cfg)
        streams = int(self.mhc_cfg.get("streams") or 4) if self.mhc else 0
        self.attn_res_cfg = cfg.attn_res
        self.attn_res = bool(self.attn_res_cfg)
        self.res_per_stream = bool(self.attn_res_cfg.get("per_stream", False)) if (self.attn_res and self.mhc) else False
        self.express_lane = (
            int(self.attn_res_cfg["express_lane"])
            if (self.res_per_stream and self.attn_res_cfg.get("express_lane") is not None)
            else None
        )
        if self.attn_res:
            q_shape = (streams, cfg.hidden_size) if self.res_per_stream else (cfg.hidden_size,)
            self.res1 = nn.Parameter(torch.zeros(*q_shape))
            self.res1_norm = _RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.res2 = nn.Parameter(torch.zeros(*q_shape))
            self.res2_norm = _RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.mhc:
            siters = int(self.mhc_cfg.get("sinkhorn_iters") or 20)
            dyn = bool(self.mhc_cfg.get("dynamic", True))
            self.mhc1 = _MHCSublayer(cfg.hidden_size, streams=streams, sinkhorn_iters=siters, dynamic=dyn, eps=cfg.rms_norm_eps)
            self.mhc2 = _MHCSublayer(cfg.hidden_size, streams=streams, sinkhorn_iters=siters, dynamic=dyn, eps=cfg.rms_norm_eps)

    def _mix(
        self,
        h: torch.Tensor,
        v1: torch.Tensor | None = None,
        *,
        state: _LayerState | None = None,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.attn is not None:
            return self.attn(h, v1, state=state, offset=offset, position_ids=position_ids, attn_mask=attn_mask)
        if self.delta is not None:
            return self.delta(h, state=state), None
        assert self.gdn2 is not None
        return self.gdn2(h, state=state), None

    def forward_plain(self, x: torch.Tensor, v1: torch.Tensor | None = None, **kw) -> tuple[torch.Tensor, torch.Tensor | None]:
        y, own = self._mix(self.ln1(x), v1, **kw)
        x = x + y
        x = x + self.mlp(self.ln2(x))
        return x, own

    def forward_res(self, blocks: list[torch.Tensor], partial: torch.Tensor | None, v1: torch.Tensor | None = None, **kw) -> tuple[torch.Tensor, torch.Tensor | None]:
        h1 = _res_mix(self.res1, self.res1_norm, blocks + ([partial] if partial is not None else []), output_norm=self.ln1)
        y1, own = self._mix(h1, v1, **kw)
        partial = y1 if partial is None else partial + y1
        h2 = _res_mix(self.res2, self.res2_norm, blocks + [partial], output_norm=self.ln2)
        y2 = self.mlp(h2)
        return partial + y2, own

    def forward_mhc(self, X: torch.Tensor, v1: torch.Tensor | None = None, **kw) -> tuple[torch.Tensor, torch.Tensor | None]:
        pre1, post1, mix1 = self.mhc1.coeffs(X)
        h1 = self.mhc1.read(X, pre1, output_norm=self.ln1)
        y1, own = self._mix(h1, v1, **kw)
        X = self.mhc1.write(X, y1, post1, mix1)
        pre2, post2, mix2 = self.mhc2.coeffs(X)
        h2 = self.mhc2.read(X, pre2, output_norm=self.ln2)
        y2 = self.mlp(h2)
        return self.mhc2.write(X, y2, post2, mix2), own

    def forward_mhc_res(self, X: torch.Tensor, shelves: list[torch.Tensor], v1: torch.Tensor | None = None, **kw) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.res_per_stream:
            X_m1 = _per_stream_res_mix(self.res1, self.res1_norm, [*shelves, X], express_lane=self.express_lane)
            pre1, post1, mix1 = self.mhc1.coeffs(X_m1)
            h1 = self.mhc1.read(X_m1, pre1, output_norm=self.ln1)
            y1, own = self._mix(h1, v1, **kw)
            X = self.mhc1.write(X, y1, post1, mix1)
            X_m2 = _per_stream_res_mix(self.res2, self.res2_norm, [*shelves, X], express_lane=self.express_lane)
            pre2, post2, mix2 = self.mhc2.coeffs(X_m2)
            h2 = self.mhc2.read(X_m2, pre2, output_norm=self.ln2)
            y2 = self.mlp(h2)
            return self.mhc2.write(X, y2, post2, mix2), own
        pre1, post1, mix1 = self.mhc1.coeffs(X)
        h1_live = self.mhc1.read(X, pre1)
        h1 = _res_mix(self.res1, self.res1_norm, [*shelves, h1_live], output_norm=self.ln1)
        y1, own = self._mix(h1, v1, **kw)
        X = self.mhc1.write(X, y1, post1, mix1)
        pre2, post2, mix2 = self.mhc2.coeffs(X)
        h2_live = self.mhc2.read(X, pre2)
        h2 = _res_mix(self.res2, self.res2_norm, [*shelves, h2_live], output_norm=self.ln2)
        y2 = self.mlp(h2)
        return self.mhc2.write(X, y2, post2, mix2), own


class OstromForCausalLM(PreTrainedModel, GenerationMixin):
    """Hugging Face CausalLM wrapper for Nothing Up Ostrom-Synthesis (`trust_remote_code=True`)."""

    config_class = OstromConfig
    base_model_prefix = ""
    _tied_weights_keys: dict[str, str] = {}

    def __init__(self, config: OstromConfig) -> None:
        super().__init__(config)
        fox_set = set(config.fox_layers or [])
        self.tok = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                _Block(config, kind, is_fox=(i in fox_set or kind == "nope_fox"))
                for i, kind in enumerate(config.ostrom_layer_types)
            ]
        )
        self.ln_f = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mhc_cfg = config.mhc
        self.mhc = bool(self.mhc_cfg)
        self.mhc_streams = int(self.mhc_cfg.get("streams") or 4) if self.mhc else 0
        self.attn_res_cfg = config.attn_res
        self.attn_res = bool(self.attn_res_cfg)
        self.res_block = int(self.attn_res_cfg.get("block") or 0) if self.attn_res else 0
        self.res_per_stream = bool(self.attn_res_cfg.get("per_stream", False)) if (self.attn_res and self.mhc) else False
        self.res_express_lane = (
            int(self.attn_res_cfg["express_lane"])
            if (self.res_per_stream and self.attn_res_cfg.get("express_lane") is not None)
            else None
        )
        if self.attn_res:
            rf_shape = (self.mhc_streams, config.hidden_size) if self.res_per_stream else (config.hidden_size,)
            self.res_f = nn.Parameter(torch.zeros(*rf_shape))
            self.res_f_norm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.tie_emb = bool(getattr(config, "tie_word_embeddings", True))
        self.head = None if self.tie_emb else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.tok

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.tok = value  # type: ignore[assignment]

    def get_output_embeddings(self) -> nn.Module | None:
        return self.head

    def _walk(
        self,
        x: torch.Tensor,
        *,
        past_key_values: OstromCache | None = None,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v1: torch.Tensor | None = None
        if self.mhc and self.attn_res:
            X = x.unsqueeze(-2).expand(*x.shape[:-1], self.mhc_streams, x.shape[-1]).contiguous()
            shelves: list[torch.Tensor] = [X] if self.res_per_stream else [x]
            n = self.res_block
            for i, layer in enumerate(self.layers):
                st = past_key_values.layers[i] if past_key_values is not None else None
                X, own = layer.forward_mhc_res(X, shelves, v1, state=st, offset=offset, position_ids=position_ids, attn_mask=attn_mask)
                if v1 is None and own is not None and layer.attn is not None and layer.attn.value_residual:
                    v1 = own
                if (i + 1) % n == 0:
                    shelves.append(X if self.res_per_stream else X.mean(dim=-2))
            if self.res_per_stream:
                final_srcs = shelves if (len(self.layers) % n == 0) else [*shelves, X]
                return _per_stream_res_mix(self.res_f, self.res_f_norm, final_srcs, express_lane=self.res_express_lane).mean(dim=-2)
            final_srcs = shelves if (len(self.layers) % n == 0) else [*shelves, X.mean(dim=-2)]
            return _res_mix(self.res_f, self.res_f_norm, final_srcs)
        if self.attn_res:
            blocks: list[torch.Tensor] = [x]
            partial: torch.Tensor | None = None
            n = self.res_block
            for i, layer in enumerate(self.layers):
                st = past_key_values.layers[i] if past_key_values is not None else None
                partial, own = layer.forward_res(blocks, partial, v1, state=st, offset=offset, position_ids=position_ids, attn_mask=attn_mask)
                if v1 is None and own is not None and layer.attn is not None and layer.attn.value_residual:
                    v1 = own
                if (i + 1) % n == 0:
                    blocks.append(partial)
                    partial = None
            return _res_mix(self.res_f, self.res_f_norm, blocks + ([partial] if partial is not None else []))
        if self.mhc:
            X = x.unsqueeze(-2).expand(*x.shape[:-1], self.mhc_streams, x.shape[-1]).contiguous()
            for i, layer in enumerate(self.layers):
                st = past_key_values.layers[i] if past_key_values is not None else None
                X, own = layer.forward_mhc(X, v1, state=st, offset=offset, position_ids=position_ids, attn_mask=attn_mask)
                if v1 is None and own is not None and layer.attn is not None and layer.attn.value_residual:
                    v1 = own
            return X.mean(dim=-2)
        for i, layer in enumerate(self.layers):
            st = past_key_values.layers[i] if past_key_values is not None else None
            x, own = layer.forward_plain(x, v1, state=st, offset=offset, position_ids=position_ids, attn_mask=attn_mask)
            if v1 is None and own is not None and layer.attn is not None and layer.attn.value_residual:
                v1 = own
        return x

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: OstromCache | None = None,
        use_cache: bool | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        B, T = input_ids.shape
        use_cache = self.config.use_cache if use_cache is None else bool(use_cache)
        if use_cache and past_key_values is None:
            past_key_values = OstromCache(len(self.layers))
        offset = past_key_values.get_seq_length() if past_key_values is not None else 0

        x = self.tok(input_ids)
        sdpa_mask: torch.Tensor | None = None
        if attention_mask is not None and attention_mask.ndim == 2:
            valid_k = attention_mask.to(dtype=torch.bool, device=x.device)
            tk = int(valid_k.shape[1])
            q_pos = torch.arange(offset, offset + T, device=x.device)[:, None]
            k_pos = torch.arange(tk, device=x.device)[None, :]
            combined = (k_pos <= q_pos)[None, :, :] & valid_k[:, None, :]
            has_any = combined.any(dim=-1, keepdim=True)
            safe_diag = torch.zeros_like(combined)
            safe_diag[:, :, 0] = True
            sdpa_mask = torch.where(has_any, combined, safe_diag).unsqueeze(1)
        elif attention_mask is not None:
            sdpa_mask = attention_mask

        x = self._walk(x, past_key_values=past_key_values, offset=offset, position_ids=position_ids, attn_mask=sdpa_mask)
        if past_key_values is not None:
            past_key_values._seen_tokens = offset + T

        h = self.ln_f(x)
        logits = self.head(h) if self.head is not None else F.linear(h, self.tok.weight)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: OstromCache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> dict:
        if past_key_values is not None and past_key_values.get_seq_length() > 0:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
            "use_cache": True,
        }
'''


def _export_bpe_tokenizer_hf(tok, out_dir: Path) -> dict[str, int]:
    """Export a Dolma2 `BPETokeniser` exposing `tok.tk.save(...)` into standard HF tokenizer files."""
    tj_path = out_dir / "tokenizer.json"
    tok.tk.save(str(tj_path))
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    special_ids: dict[str, int] = {}
    for item in tj.get("added_tokens") or []:
        if isinstance(item, dict) and isinstance(item.get("content"), str) and "id" in item:
            if item.get("special") or (item["content"].startswith("<") and item["content"].endswith(">")):
                special_ids[item["content"]] = int(item["id"])
    bos_tok = "<bos>" if "<bos>" in special_ids else "<s>"
    eos_tok = "<end>" if "<end>" in special_ids else ("<eos>" if "<eos>" in special_ids else "</s>")
    unk_tok = "<unk>" if "<unk>" in special_ids else eos_tok
    pad_tok = "<pad>" if "<pad>" in special_ids else unk_tok
    (out_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "bos_token": bos_tok,
                "eos_token": eos_tok,
                "unk_token": unk_tok,
                "pad_token": pad_tok,
                "additional_special_tokens": [
                    t for t in special_ids if t not in (bos_tok, eos_tok, unk_tok, pad_tok)
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": bos_tok,
                "eos_token": eos_tok,
                "unk_token": unk_tok,
                "pad_token": pad_tok,
                "model_max_length": 8192,
                "clean_up_tokenization_spaces": False,
                "chat_template": NOTHINGUP_AGENT_CHAT_TEMPLATE,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return special_ids


def export_hf_ostrom(
    spec: dict,
    weights: dict[str, np.ndarray],
    out_dir: Path,
    *,
    tok=None,
    dtype: str = "bfloat16",
    model_name: str = "Ostrom 384M",
    repo_id: str = "NothingUp/Ostrom-384M",
    licence: str = "apache-2.0",
) -> Path:
    """Export an Ostrom-Synthesis checkpoint (`mHC + Block AttnRes + KDA + GDN-2 + NoPE-FoX`) for Hugging Face.

    Writes `model.safetensors`, `config.json` (with `auto_map`), standalone `configuration_ostrom.py`,
    standalone PyTorch `modeling_ostrom.py`, `generation_config.json`, `chat_template.jinja`, tokenizer files,
    and `README.md`. Drops training-only `mtp.*` / `mtp_heads.*` tensors and keeps `.A_log/.dt_bias/.vmix` in float32.
    """
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    infer_weights = {k: v for k, v in weights.items() if not k.startswith(("mtp.", "mtp_heads."))}
    _refuse_ostrom_unsupported(spec, infer_weights, "export_hf_ostrom")
    info = _infer_ostrom_architecture(spec, infer_weights)

    m = spec.get("model") or {}
    layout = m.get("layout") if isinstance(m.get("layout"), list) else []
    dn_cfg = components.ext_switches(m).get("deltanet") or {}
    gdn2_cfg = components.ext_switches(m).get("gdn2") or {}

    # Preserve exact mHC dynamic flag and AttnRes per_stream / express_lane
    mhc_cfg: dict | None = None
    if info["mhc"] is not None:
        raw_mhc = m.get("mhc") if isinstance(m.get("mhc"), dict) else {}
        has_dyn = any(k.endswith(".mhc1.proj.weight") or k.endswith(".mhc2.proj.weight") for k in infer_weights)
        mhc_cfg = {
            **info["mhc"],
            "dynamic": bool(raw_mhc.get("dynamic", has_dyn)),
        }

    attn_res_cfg: dict | None = None
    if info["attn_res"] is not None:
        raw_ar = m.get("attn_res") if isinstance(m.get("attn_res"), dict) else {}
        per_stream = bool(raw_ar.get("per_stream", ("res_f" in infer_weights and infer_weights["res_f"].ndim == 2)))
        attn_res_cfg = {
            **info["attn_res"],
            "per_stream": per_stream,
        }
        if raw_ar.get("express_lane") is not None:
            attn_res_cfg["express_lane"] = int(raw_ar["express_lane"])

    # Infer KDA & GDN-2 allow_neg_eigval and GDN-2 geometry independently
    kda_allow_neg = bool(dn_cfg.get("allow_neg_eigval", False))
    for entry in layout:
        if isinstance(entry, dict) and entry.get("mixer") in ("kda", "deltanet"):
            if isinstance(entry.get("deltanet"), dict) and "allow_neg_eigval" in entry["deltanet"]:
                kda_allow_neg = bool(entry["deltanet"]["allow_neg_eigval"])
                break

    gdn2_allow_neg = bool(gdn2_cfg.get("allow_neg_eigval", dn_cfg.get("allow_neg_eigval", True)))
    for entry in layout:
        if isinstance(entry, dict) and entry.get("mixer") == "gdn2":
            entry_g = entry.get("gdn2") if isinstance(entry.get("gdn2"), dict) else None
            entry_d = entry.get("deltanet") if isinstance(entry.get("deltanet"), dict) else None
            if entry_g is not None and "allow_neg_eigval" in entry_g:
                gdn2_allow_neg = bool(entry_g["allow_neg_eigval"])
                break
            if entry_d is not None and "allow_neg_eigval" in entry_d:
                gdn2_allow_neg = bool(entry_d["allow_neg_eigval"])
                break

    first_gdn2 = next((i for i, t in enumerate(info["layer_types"]) if t == "gdn2"), None)
    if first_gdn2 is not None:
        gp = f"layers.{first_gdn2}.gdn2"
        gdn2_head_dim = int(infer_weights[f"{gp}.norm.weight"].shape[0])
        gdn2_heads = max(1, int(infer_weights[f"{gp}.A_log"].shape[0]) // max(1, gdn2_head_dim))
        gdn2_conv = int(infer_weights[f"{gp}.conv_w"].shape[1])
    else:
        gdn2_heads = int(gdn2_cfg.get("heads") or info["deltanet_heads"])
        gdn2_head_dim = int(gdn2_cfg.get("head_dim") or info["deltanet_head_dim"])
        gdn2_conv = int(gdn2_cfg.get("d_conv") or info["deltanet_conv"])

    attn_forget_bias = any(k.endswith(".attn.forget_proj.bias") for k in infer_weights)

    t_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    tensors = {}
    for k, v in infer_weights.items():
        arr = np.asarray(v)
        keep_f32 = k.endswith(OSTROM_F32_DYNAMICS_SUFFIXES)
        tensors[k] = torch.from_numpy(arr).to(torch.float32 if keep_f32 else t_dtype)
    save_file(tensors, str(out_dir / "model.safetensors"))

    special_ids: dict[str, int] = {}
    if tok is not None:
        if hasattr(tok, "tk"):
            special_ids = _export_bpe_tokenizer_hf(tok, out_dir)
        else:
            special_ids = _export_spm_tokenizer_hf(tok, out_dir)

    bos_id = int(special_ids.get("<bos>", getattr(tok, "bos_id", 1) if tok is not None else 1))
    eos_ids = sorted(
        {
            i
            for i in (
                special_ids.get("<end>"),
                special_ids.get("<eos>"),
                int(getattr(tok, "eos_id", 2)) if tok is not None else 2,
            )
            if isinstance(i, int) and i >= 0
        }
    )
    primary_eos = special_ids.get("<end>", eos_ids[0] if eos_ids else 2)

    cfg = {
        "architectures": ["OstromForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_ostrom.OstromConfig",
            "AutoModelForCausalLM": "modeling_ostrom.OstromForCausalLM",
        },
        "model_type": "ostrom",
        "vocab_size": info["vocab"],
        "hidden_size": info["width"],
        "intermediate_size": info["intermediate"],
        "num_hidden_layers": info["layers"],
        "layer_types": [
            "full_attention" if t in ("nope_fox", "full_attention", "attention") else "linear_attention"
            for t in info["layer_types"]
        ],
        "ostrom_layer_types": info["layer_types"],
        "fox_layers": info["fox_layers"],
        "num_attention_heads": info["heads"],
        "num_key_value_heads": info["kv_heads"],
        "head_dim": info["head_dim"],
        "max_position_embeddings": info["context"],
        "rms_norm_eps": 1e-5,
        "positions": info["positions"],
        "rope_theta": info["rope_base"],
        "qk_norm": info["qk_norm"],
        "value_residual": info["value_residual"],
        "attn_gate": info["attn_gate"],
        "attn_forget_gate": bool(info["fox_layers"]),
        "attn_forget_bias": attn_forget_bias,
        "feed_forward": info["ffn"],
        "tie_word_embeddings": not info["untied"],
        "deltanet_heads": info["deltanet_heads"],
        "deltanet_head_dim": info["deltanet_head_dim"],
        "deltanet_conv": info["deltanet_conv"],
        "allow_neg_eigval": kda_allow_neg,
        "gdn2_heads": gdn2_heads,
        "gdn2_head_dim": gdn2_head_dim,
        "gdn2_conv": gdn2_conv,
        "gdn2_allow_neg_eigval": gdn2_allow_neg,
        "mhc": mhc_cfg,
        "attn_res": attn_res_cfg,
        "use_cache": True,
        "bos_token_id": bos_id,
        "eos_token_id": eos_ids if len(eos_ids) > 1 else primary_eos,
        "pad_token_id": 0,
        "torch_dtype": dtype,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": bos_id,
                "eos_token_id": eos_ids if len(eos_ids) > 1 else primary_eos,
                "pad_token_id": 0,
                "do_sample": False,
                "max_new_tokens": 256,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "chat_template.jinja").write_text(NOTHINGUP_AGENT_CHAT_TEMPLATE, encoding="utf-8")
    (out_dir / "configuration_ostrom.py").write_text(_CONFIGURATION_OSTROM_PY, encoding="utf-8")
    (out_dir / "modeling_ostrom.py").write_text(_MODELING_OSTROM_PY, encoding="utf-8")

    total_params = sum(int(np.asarray(v).size) for v in infer_weights.values())
    n_kda = sum(1 for t in info["layer_types"] if t in ("kda", "linear_attention"))
    n_gdn2 = sum(1 for t in info["layer_types"] if t == "gdn2")
    n_fox = len(info["fox_layers"])
    readme = (
        f"---\nlicense: {licence}\nlanguage:\n- en\npipeline_tag: text-generation\ntags:\n"
        f"- nothingup\n- ostrom\n- mhc\n- attn-res\n- kda\n- gdn2\n- fox\n---\n\n"
        f"# {model_name}\n\n"
        f"- **Parameters:** {total_params:,}\n"
        f"- **Backbone:** {n_kda}× KDA + {n_gdn2}× GDN-2 + {n_fox}× NoPE-FoX "
        f"(`{info['heads']}Q/{info['kv_heads']}KV`, `hd={info['head_dim']}`)\n"
        f"- **Residual Routing:** `mhc={mhc_cfg}`, `attn_res={attn_res_cfg}`\n"
        f"- **Features:** SwiGLU (`{info['intermediate']}`), QK-Norm={info['qk_norm']}, "
        f"Value Residual={info['value_residual']}, Attention Gate={info['attn_gate']}\n"
        f"- **Quickstart:** `AutoModelForCausalLM.from_pretrained({repo_id!r}, trust_remote_code=True)`\n"
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return out_dir
